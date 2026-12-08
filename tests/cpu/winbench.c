#include <stdio.h>
#include <stdint.h>
#include <windows.h>
int main(void){
  SYSTEM_INFO si; GetNativeSystemInfo(&si);
  printf("hello from %s Windows code, native arch=%u, %lu cpus\n",
#if defined(__x86_64__)
  "x86-64",
#else
  "arm64",
#endif
  si.wProcessorArchitecture, si.dwNumberOfProcessors);
  LARGE_INTEGER f,a,b; QueryPerformanceFrequency(&f); QueryPerformanceCounter(&a);
  uint64_t h=1469598103934665603ULL; unsigned n=0;
  for(uint32_t i=2;i<3000000;i++){int p=1;for(uint32_t d=2;d*d<=i;d++)if(i%d==0){p=0;break;}if(p){n++;h=(h^i)*1099511628211ULL;}}
  QueryPerformanceCounter(&b);
  printf("primes=%u hash=%016llx time=%.3f s\n",n,(unsigned long long)h,(double)(b.QuadPart-a.QuadPart)/f.QuadPart);
  return 0;
}
