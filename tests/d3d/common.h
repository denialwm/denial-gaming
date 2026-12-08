#include <windows.h>
#include <stdio.h>
#include <math.h>
static LRESULT CALLBACK proc(HWND h, UINT m, WPARAM w, LPARAM l){ if(m==WM_DESTROY){PostQuitMessage(0);return 0;} return DefWindowProcW(h,m,w,l); }
static HWND make_window(const wchar_t *title){
  WNDCLASSW c={0}; c.lpfnWndProc=proc; c.hInstance=GetModuleHandleW(0); c.lpszClassName=L"t"; c.hCursor=LoadCursorW(0,(LPCWSTR)IDC_ARROW); RegisterClassW(&c);
  HWND h=CreateWindowW(L"t",title,WS_OVERLAPPEDWINDOW|WS_VISIBLE,100,100,1280,720,0,0,c.hInstance,0); return h; }
static int pump(void){ MSG m; while(PeekMessageW(&m,0,0,0,PM_REMOVE)){ if(m.message==WM_QUIT) return 0; TranslateMessage(&m); DispatchMessageW(&m);} return 1; }
static double secs(void){ LARGE_INTEGER f,c; QueryPerformanceFrequency(&f); QueryPerformanceCounter(&c); return (double)c.QuadPart/f.QuadPart; }
#define CHECK(x) do{ HRESULT _h=(x); if(FAILED(_h)){ printf("FAILED %s: 0x%08lx\n",#x,(unsigned long)_h); return 1; } }while(0)
