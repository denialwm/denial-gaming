/* Zero-touch original FidelityFX DLL discovery and loader for Wine/Proton
 * builtin overrides (WINEDLLPATH + WINEDLLOVERRIDES="...=b").
 *
 * Supports both:
 *   1. Manual placement: sibling *_orig.dll beside the shim.
 *   2. Zero-touch builtin mode: finds the game's unmodified DLL in the game
 *      directory (via exe path / STEAM_COMPAT_INSTALL_PATH) and loads it under
 *      a private temporary alias in Z:\tmp so Wine's =b override never recurses.
 */
#ifndef FFX_ORIG_LOADER_H
#define FFX_ORIG_LOADER_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <wchar.h>
#include <windows.h>

#ifndef SYMBOLIC_LINK_FLAG_ALLOW_UNPRIVILEGED_CREATE
#define SYMBOLIC_LINK_FLAG_ALLOW_UNPRIVILEGED_CREATE 0x2
#endif

static int ffx_is_wine_builtin_file(const wchar_t *path)
{
	HANDLE h = CreateFileW(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
			       NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
	if (h == INVALID_HANDLE_VALUE)
		return 1; /* unreadable -> ignore */
	BYTE hdr[0x60];
	DWORD rd = 0;
	int is_bi = 0;
	if (ReadFile(h, hdr, sizeof(hdr), &rd, NULL) && rd == sizeof(hdr)) {
		if (memcmp(hdr + 0x40, "Wine builtin DLL", 16) == 0)
			is_bi = 1;
	}
	CloseHandle(h);
	return is_bi;
}

static int ffx_skip_subdir(const wchar_t *name)
{
	static const wchar_t *const skip[] = {
		L".", L"..", L"Content", L"Paks", L"Movies", L"Saved",
		L"ShaderCache", L"Shaders", L"Logs", L"Config", L"WebCache",
		L"Localizations", L"Localization", L"Audio", L"Sound",
		L"Textures", L"Maps", L"Assets", L".git", L"node_modules",
		NULL,
	};
	for (int i = 0; skip[i]; i++) {
		if (_wcsicmp(name, skip[i]) == 0)
			return 1;
	}
	return 0;
}

static int ffx_search_dir_for_dll(const wchar_t *dir, const wchar_t *target,
				  int depth, wchar_t *out, DWORD cap)
{
	if (depth > 6)
		return 0;

	/* Direct check in this directory first */
	wchar_t cand[MAX_PATH];
	int n = _snwprintf(cand, MAX_PATH, L"%ls\\%ls", dir, target);
	if (n > 0 && n < MAX_PATH) {
		DWORD attr = GetFileAttributesW(cand);
		if (attr != INVALID_FILE_ATTRIBUTES && !(attr & FILE_ATTRIBUTE_DIRECTORY) &&
		    !ffx_is_wine_builtin_file(cand)) {
			wcsncpy(out, cand, cap - 1);
			out[cap - 1] = 0;
			return 1;
		}
	}

	if (depth == 6)
		return 0;

	wchar_t pat[MAX_PATH];
	n = _snwprintf(pat, MAX_PATH, L"%ls\\*", dir);
	if (n <= 0 || n >= MAX_PATH)
		return 0;

	WIN32_FIND_DATAW fd;
	HANDLE hf = FindFirstFileW(pat, &fd);
	if (hf == INVALID_HANDLE_VALUE)
		return 0;

	int found = 0;
	do {
		if (!(fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY))
			continue;
		if (ffx_skip_subdir(fd.cFileName))
			continue;
		wchar_t sub[MAX_PATH];
		n = _snwprintf(sub, MAX_PATH, L"%ls\\%ls", dir, fd.cFileName);
		if (n > 0 && n < MAX_PATH) {
			if (ffx_search_dir_for_dll(sub, target, depth + 1, out, cap)) {
				found = 1;
				break;
			}
		}
	} while (FindNextFileW(hf, &fd));

	FindClose(hf);
	return found;
}

static int ffx_unix_to_wine_path(const char *upath, wchar_t *out, DWORD cap)
{
	if (!upath || upath[0] != '/')
		return 0;
	if (cap < 4)
		return 0;
	out[0] = L'Z';
	out[1] = L':';
	DWORD wi = 2;
	for (size_t i = 0; upath[i] && wi + 1 < cap; i++) {
		char c = upath[i];
		out[wi++] = (c == '/') ? L'\\' : (wchar_t)(unsigned char)c;
	}
	/* Strip trailing backslash */
	while (wi > 3 && out[wi - 1] == L'\\')
		wi--;
	out[wi] = 0;
	return 1;
}

static int ffx_find_orig_dll_path(HMODULE self_mod, const wchar_t *dll_name,
				  const wchar_t *orig_name,
				  wchar_t *out_path, DWORD cap,
				  int *out_is_direct_orig)
{
	out_path[0] = 0;
	*out_is_direct_orig = 0;

	/* 1) Check sibling *_orig.dll next to our shim (manual placement mode) */
	if (self_mod) {
		wchar_t self_path[MAX_PATH];
		DWORD len = GetModuleFileNameW(self_mod, self_path, MAX_PATH);
		if (len > 0 && len < MAX_PATH - 48) {
			wchar_t *slash = wcsrchr(self_path, L'\\');
			if (!slash) slash = wcsrchr(self_path, L'/');
			if (slash) {
				wcscpy(slash + 1, orig_name);
				DWORD attr = GetFileAttributesW(self_path);
				if (attr != INVALID_FILE_ATTRIBUTES && !(attr & FILE_ATTRIBUTE_DIRECTORY)) {
					wcsncpy(out_path, self_path, cap - 1);
					out_path[cap - 1] = 0;
					*out_is_direct_orig = 1;
					return 1;
				}
			}
		}
	}

	/* 2) Check Steam game install directory (STEAM_COMPAT_INSTALL_PATH) */
	const char *steam_dir = getenv("STEAM_COMPAT_INSTALL_PATH");
	if (steam_dir && steam_dir[0] == '/') {
		wchar_t wdir[MAX_PATH];
		if (ffx_unix_to_wine_path(steam_dir, wdir, MAX_PATH) &&
		    ffx_search_dir_for_dll(wdir, dll_name, 0, out_path, cap)) {
			return 1;
		}
	}

	/* 3) Walk up from main executable directory (handles non-Steam / denial-wine) */
	wchar_t exe_dir[MAX_PATH];
	DWORD elen = GetModuleFileNameW(NULL, exe_dir, MAX_PATH);
	if (elen > 0 && elen < MAX_PATH) {
		for (int up = 0; up < 4; up++) {
			wchar_t *slash = wcsrchr(exe_dir, L'\\');
			if (!slash) slash = wcsrchr(exe_dir, L'/');
			if (!slash || slash <= exe_dir + 2)
				break;
			*slash = 0;
			if (ffx_search_dir_for_dll(exe_dir, dll_name, 0, out_path, cap))
				return 1;
		}
	}

	return 0;
}

static void ffx_sweep_stale_aliases(const wchar_t *dir)
{
	wchar_t pat[MAX_PATH];
	if (_snwprintf(pat, MAX_PATH, L"%ls\\denial-ffx-orig-*.dll", dir) <= 0)
		return;
	WIN32_FIND_DATAW fd;
	HANDLE hf = FindFirstFileW(pat, &fd);
	if (hf == INVALID_HANDLE_VALUE)
		return;
	do {
		if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)
			continue;
		wchar_t p[MAX_PATH];
		if (_snwprintf(p, MAX_PATH, L"%ls\\%ls", dir, fd.cFileName) > 0)
			DeleteFileW(p); /* succeeds for exited PIDs, fails harmlessly if mapped */
	} while (FindNextFileW(hf, &fd));
	FindClose(hf);
}

static void ffx_pick_alias_dir(wchar_t *out_dir, DWORD cap)
{
	/* Prefer $HOME/.cache/denial-ffx (same filesystem as Steam games -> 0-byte
	 * instant hardlinks, zero tmpfs RAM used!) */
	const char *home = getenv("HOME");
	if (home && home[0] == '/') {
		wchar_t whome[MAX_PATH];
		if (ffx_unix_to_wine_path(home, whome, MAX_PATH)) {
			wchar_t c1[MAX_PATH], c2[MAX_PATH];
			if (_snwprintf(c1, MAX_PATH, L"%ls\\.cache", whome) > 0 &&
			    _snwprintf(c2, MAX_PATH, L"%ls\\.cache\\denial-ffx", whome) > 0) {
				CreateDirectoryW(c1, NULL);
				CreateDirectoryW(c2, NULL);
				DWORD attr = GetFileAttributesW(c2);
				if (attr != INVALID_FILE_ATTRIBUTES && (attr & FILE_ATTRIBUTE_DIRECTORY)) {
					wcsncpy(out_dir, c2, cap - 1);
					out_dir[cap - 1] = 0;
					return;
				}
			}
		}
	}
	if (GetTempPathW(cap, out_dir) == 0)
		wcsncpy(out_dir, L"C:\\", cap - 1);
	size_t tlen = wcslen(out_dir);
	while (tlen > 3 && out_dir[tlen - 1] == L'\\')
		out_dir[--tlen] = 0;
}

static HMODULE ffx_load_orig_dll(HMODULE self_mod, const wchar_t *dll_name,
				 const wchar_t *orig_name, const wchar_t *tag,
				 wchar_t *out_real_path, DWORD real_cap,
				 wchar_t *out_tmp_path, DWORD tmp_cap)
{
	out_real_path[0] = 0;
	out_tmp_path[0] = 0;

	int is_direct = 0;
	if (!ffx_find_orig_dll_path(self_mod, dll_name, orig_name, out_real_path, real_cap, &is_direct))
		return NULL;

	if (is_direct)
		return LoadLibraryW(out_real_path);

	/* Zero-touch builtin mode: hardlink (0 bytes RAM/disk!) or copy the real DLL
	 * under a non-matching basename so Wine's WINEDLLOVERRIDES="...=b" never
	 * intercepts our load. */
	wchar_t alias_dir[MAX_PATH];
	ffx_pick_alias_dir(alias_dir, MAX_PATH);
	ffx_sweep_stale_aliases(alias_dir);

	wchar_t alias[MAX_PATH];
	_snwprintf(alias, MAX_PATH, L"%ls\\denial-ffx-orig-%lu-%ls.dll",
		   alias_dir, (unsigned long)GetCurrentProcessId(), tag);
	DeleteFileW(alias);

	HMODULE h = NULL;
	if (CreateHardLinkW(alias, out_real_path, NULL)) {
		h = LoadLibraryW(alias);
		if (h == self_mod) {
			FreeLibrary(h);
			h = NULL;
			DeleteFileW(alias);
		}
	}
	if (!h) {
		BOOL linked = CreateSymbolicLinkW(alias, out_real_path, SYMBOLIC_LINK_FLAG_ALLOW_UNPRIVILEGED_CREATE);
		if (!linked)
			linked = CreateSymbolicLinkW(alias, out_real_path, 0);
		if (linked) {
			h = LoadLibraryW(alias);
			if (h == self_mod) {
				FreeLibrary(h);
				h = NULL;
				DeleteFileW(alias);
			}
		}
	}
	if (!h) {
		if (CopyFileW(out_real_path, alias, FALSE)) {
			h = LoadLibraryW(alias);
			if (h == self_mod) {
				FreeLibrary(h);
				h = NULL;
				DeleteFileW(alias);
			}
		}
	}
	if (h) {
		wcsncpy(out_tmp_path, alias, tmp_cap - 1);
		out_tmp_path[tmp_cap - 1] = 0;
	}
	return h;
}

#endif /* FFX_ORIG_LOADER_H */
