// Code in one process rewritten by another through /proc/PID/mem (what
// wineserver does for WriteProcessMemory). Does the child run the new code?
#define _GNU_SOURCE
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

int main(int argc, char **argv) {
	int via_mem = argc < 2;
	// f: mov eax, 1; ret  -> patched to mov eax, 2
	unsigned char *f = mmap(0, 4096, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	unsigned char code[] = {0xb8, 1, 0, 0, 0, 0xc3};
	for (int i = 0; i < 6; i++) f[i] = code[i];
	mprotect(f, 4096, PROT_READ | PROT_EXEC);
	int (*fn)(void) = (int (*)(void))f;
	int p[2];
	pipe(p);
	pid_t c = fork();
	if (c == 0) {
		long spins = 0;
		write(p[1], "r", 1);
		time_t t0 = time(0);
		while (fn() == 1) {
			spins++;
			if (time(0) - t0 > 3) { printf("child: still old code after 3 s\n"); fflush(stdout); _exit(1); }
		}
		printf("child: sees new code after %ld calls\n", spins); fflush(stdout);
		_exit(0);
	}
	char b;
	read(p[0], &b, 1);
	usleep(200000);
	unsigned char two = 2;
	if (via_mem) {
		char path[64];
		snprintf(path, sizeof path, "/proc/%d/mem", c);
		int fd = open(path, O_RDWR);
		if (fd < 0 || pwrite(fd, &two, 1, (off_t)(unsigned long)(f + 1)) != 1) { perror("pwrite"); kill(c, 9); }
		puts("parent: wrote via /proc/PID/mem");
	}
	int st;
	waitpid(c, &st, 0);
	return WEXITSTATUS(st);
}
