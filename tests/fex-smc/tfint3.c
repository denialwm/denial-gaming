// int3 executed with the trap flag set: what RIP, trap number and si_code
// does the SIGTRAP handler see? Real x86-64 Linux: one #BP trap, rip just
// past the int3, trapno 3, si_code SI_KERNEL (0x80).
#define _GNU_SOURCE
#include <signal.h>
#include <stdio.h>
#include <string.h>
#include <ucontext.h>

extern char int3_at[], int3_tf[];
static char *base;
static volatile int n;
static void h(int s, siginfo_t *si, void *u) {
	ucontext_t *uc = u;
	long long rip = uc->uc_mcontext.gregs[REG_RIP];
	printf("trap %d: rip=int3%+lld trapno=%lld si_code=%#x\n", n, rip - (long long)base,
	       (long long)uc->uc_mcontext.gregs[REG_TRAPNO], si->si_code);
	uc->uc_mcontext.gregs[REG_EFL] &= ~0x100LL; // clear TF
	if (++n > 4) _exit(1);
}
int main(void) {
	struct sigaction sa;
	memset(&sa, 0, sizeof(sa));
	sa.sa_sigaction = h;
	sa.sa_flags = SA_SIGINFO;
	sigaction(SIGTRAP, &sa, 0);
	puts("plain int3:");
	base = int3_at;
	__asm__ volatile("jmp 1f\n1:\n");
	n = 0;
	__asm__ volatile(".globl int3_at\nint3_at: int3\nnop\n");
	puts("int3 with TF set:");
	base = int3_tf;
	n = 0;
	__asm__ volatile("pushfq\norq $0x100,(%%rsp)\npopfq\n.globl int3_tf\nint3_tf: int3\nnop\n" ::: "memory", "cc");
	puts("done");
	return 0;
}
