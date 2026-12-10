#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <stdint.h>
#ifndef MADV_PAGEOUT
#define MADV_PAGEOUT 21
#endif
static double now(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec*1e3+t.tv_nsec/1e6;}
static long swapkb(){FILE*f=fopen("/proc/self/smaps_rollup","r");char l[256];long v=0;while(fgets(l,256,f))if(!strncmp(l,"Swap:",5))sscanf(l+5,"%ld",&v);fclose(f);return v;}
static long rsskb(){FILE*f=fopen("/proc/self/smaps_rollup","r");char l[256];long v=0;while(fgets(l,256,f))if(!strncmp(l,"Rss:",4))sscanf(l+4,"%ld",&v);fclose(f);return v;}
int main(int c,char**v){
 size_t mb=c>1?atoi(c>1?v[1]:"128"):128, n=mb<<20, P=4096;
 const char*kind=c>2?v[2]:"mixed";
 uint8_t*m=mmap(0,n,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
 uint64_t x=88172645463325252ull;
 for(size_t p=0;p<n/P;p++){uint8_t*q=m+p*P;
  int k=!strcmp(kind,"zero")?0:!strcmp(kind,"random")?2:!strcmp(kind,"struct")?1:(p%3);
  if(k==0){memset(q,0,P);q[0]=1;} /* touched, mostly zero (heap never filled) */
  else if(k==1){for(int i=0;i<P/8;i++){uint64_t*w=(uint64_t*)q+i;*w=(i%4==0)?(0x7ff000000000ull+(p<<12)+i*16):(i%4==1?i&7:0);}} /* pointer/table-like */
  else {for(int i=0;i<P/8;i++){x^=x<<13;x^=x>>7;x^=x<<17;((uint64_t*)q)[i]=x;}}
 }
 long r0=rsskb();double t=now();
 madvise(m,n,MADV_PAGEOUT);double tp=now()-t;
 long s=swapkb(),r1=rsskb();
 printf("%s %zu MiB: rss %ld->%ld MiB, swap %ld MiB, pageout %.1f ms (%.2f us/page)\n",kind,mb,r0/1024,r1/1024,s/1024,tp,tp*1000/(n/P));
 /* fault back: sequential, then random, single page each */
 size_t np=n/P;volatile uint8_t sink=0;double* lat=malloc(np*8);
 for(size_t p=0;p<np;p+=1){double a=now();sink+=m[p*P+8];lat[p]=(now()-a)*1000;}
 double sum=0,mx=0;size_t slow=0;for(size_t p=0;p<np;p++){sum+=lat[p];if(lat[p]>mx)mx=lat[p];if(lat[p]>100)slow++;}
 /* p50/p99 */
 int cmp(const void*a,const void*b){double d=*(double*)a-*(double*)b;return d<0?-1:d>0;}
 qsort(lat,np,8,cmp);
 printf("  fault-back (us/page): mean %.1f p50 %.1f p99 %.1f max %.0f, >100us: %zu of %zu; swap now %ld MiB\n",sum/np,lat[np/2],lat[np*99/100],mx,slow,np,swapkb()/1024);
 return 0;}
