#include <stdio.h>
#include <stdint.h>
#include <time.h>
#include <sys/utsname.h>
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
int main(void){
  struct utsname u; uname(&u);
  printf("hello from %s code, kernel says machine=%s\n",
#ifdef __x86_64__
  "x86-64",
#else
  "aarch64",
#endif
  u.machine);
  double t=now(); uint64_t h=1469598103934665603ULL; unsigned n=0;
  for(uint32_t i=2;i<3000000;i++){int p=1;for(uint32_t d=2;d*d<=i;d++)if(i%d==0){p=0;break;}if(p){n++;h=(h^i)*1099511628211ULL;}}
  printf("primes=%u hash=%016llx time=%.3f s\n",n,(unsigned long long)h,now()-t);
}
