// rdtscp followed by psllq on an ARM64 SVE host: Linux svc #0 discards SVE
// predicate registers (p0..p15). FEX's ProcessorID handler must restore its
// constant SVE predicates (PRED_TMP_16B / PRED_TMP_32B / PRED_X87_SVEOPT)
// after SYS_getcpu, otherwise subsequent SVE merging-predicated ops (such as
// psllq) become no-ops until the next full FillStaticRegs().
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <sys/mman.h>

static char *guard_page;

static void segv_handler(int s, siginfo_t *si, void *uc) {
	(void)s;
	(void)si;
	(void)uc;
	mprotect(guard_page, 4096, PROT_READ | PROT_WRITE);
}

__attribute__((noinline))
static uint64_t run_case(int mode) {
	uint64_t val = 2, sh = 5, res;
	if (mode == 1) {
		unsigned int aux;
		uint32_t lo, hi;
		__asm__ volatile("rdtscp" : "=a"(lo), "=d"(hi), "=c"(aux));
	} else if (mode == 2) {
		volatile char x = guard_page[0];
		(void)x;
	}
	__asm__ volatile(
		"movq %1, %%xmm1\n\t"
		"movq %2, %%xmm5\n\t"
		"psllq %%xmm5, %%xmm1\n\t"
		"movq %%xmm1, %0\n\t"
		: "=&r"(res) : "r"(val), "r"(sh) : "xmm1", "xmm5"
	);
	return res;
}

int main(void) {
	guard_page = mmap(NULL, 4096, PROT_READ | PROT_WRITE,
	                  MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	struct sigaction sa = {0};
	sa.sa_sigaction = segv_handler;
	sa.sa_flags = SA_SIGINFO;
	sigaction(SIGSEGV, &sa, NULL);

	// Warm up JIT blocks before measuring hot paths.
	run_case(0);
	run_case(1);
	mprotect(guard_page, 4096, PROT_NONE);
	run_case(2);

	uint64_t a = run_case(0);
	uint64_t b = run_case(1);
	mprotect(guard_page, 4096, PROT_NONE);
	uint64_t c = run_case(2);

	printf("normal=%lu rdtscp=%lu sigsegv=%lu (expect 64)\n",
	       (unsigned long)a, (unsigned long)b, (unsigned long)c);
	return (a == 64 && b == 64 && c == 64) ? 0 : 1;
}
