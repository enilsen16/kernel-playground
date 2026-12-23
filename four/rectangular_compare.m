#import <Foundation/Foundation.h>
#import <Accelerate/Accelerate.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include <arm_neon.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>

#define ISSUE(op, value) do { register uint64_t arg __asm__("x9")=(uint64_t)(value); \
    __asm__ volatile(".word (0x201009 + (" #op " << 5))" :: "r"(arg) : "memory"); } while(0)

static int M,K,P; static float *A,*B,*C,*L,*R,*ref;
static double now(void){return clock_gettime_nsec_np(CLOCK_UPTIME_RAW)*1e-9;}
static void pack(void) {
  for(int i=0;i<M;i++) for(int k=0;k<K;k++) {
    int o=(i/32)*32*K+k*32+i%32; L[o]=A[i*K+k];
  }
  for(int k=0;k<K;k++) for(int j=0;j<P;j++) {
    int o=(j/32)*32*K+k*32+j%32; R[o]=B[k*P+j];
  }
}
static void amx_range(int begin, int end) {
  __asm__ volatile("nop\n nop\n nop\n .word 0x201220" ::: "memory");
  for(int i=begin;i<end;i+=32) for(int j=0;j<P;j+=32) { int mr=M-i<32?M-i:32, nr=P-j<32?P-j:32;
    if(mr<32||nr<32) continue;
    for(int k=0;k<K;k++) { ISSUE(0,(uintptr_t)(R+(j/32)*32*K+k*32)|(1ull<<62)); ISSUE(1,(uintptr_t)(L+(i/32)*32*K+k*32)|(1ull<<62)); uint64_t z=k?0:1ull<<27;
      ISSUE(12,z); ISSUE(12,z|(1<<20)|(64<<10)); ISSUE(12,z|(2<<20)|64); ISSUE(12,z|(3<<20)|(64<<10)|64); }
    for(int r=0;r<16;r++) for(int q=0;q<4;q++) ISSUE(5,(uintptr_t)(C+(i+r+16*(q/2))*P+j+16*(q%2))|((uint64_t)(4*r+q)<<56));
  }
  __asm__ volatile("nop\n nop\n nop\n .word 0x201221" ::: "memory");
}
static int thread_count;
static void *amx_thread(void *arg) { int id=(int)(intptr_t)arg; int tiles=(M+31)/32, per=(tiles+thread_count-1)/thread_count; int begin=id*per*32, end=(id+1)*per*32<M?(id+1)*per*32:M; if(begin<M) amx_range(begin,end); return NULL; }
static double amx_run(int threads) { thread_count=threads; pthread_t ts[8]; double t=now(); for(int i=0;i<threads;i++) pthread_create(&ts[i],NULL,amx_thread,(void *)(intptr_t)i); for(int i=0;i<threads;i++) pthread_join(ts[i],NULL); return now()-t; }
static double accel(void){ memset(C,0,(size_t)M*P*4); double t=now(); cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,M,P,K,1,A,K,B,P,0,C,P); return now()-t; }
static double metal(void){ id<MTLDevice>d=MTLCreateSystemDefaultDevice(); id<MTLCommandQueue>q=[d newCommandQueue]; MPSMatrixDescriptor *ad=[MPSMatrixDescriptor matrixDescriptorWithRows:M columns:K rowBytes:K*4 dataType:MPSDataTypeFloat32],*bd=[MPSMatrixDescriptor matrixDescriptorWithRows:K columns:P rowBytes:P*4 dataType:MPSDataTypeFloat32],*cd=[MPSMatrixDescriptor matrixDescriptorWithRows:M columns:P rowBytes:P*4 dataType:MPSDataTypeFloat32]; id<MTLBuffer>ab=[d newBufferWithBytes:A length:(size_t)M*K*4 options:MTLResourceStorageModeShared],bb=[d newBufferWithBytes:B length:(size_t)K*P*4 options:MTLResourceStorageModeShared],cb=[d newBufferWithLength:(size_t)M*P*4 options:MTLResourceStorageModeShared]; MPSMatrix *ma=[[MPSMatrix alloc]initWithBuffer:ab descriptor:ad],*mb=[[MPSMatrix alloc]initWithBuffer:bb descriptor:bd],*mc=[[MPSMatrix alloc]initWithBuffer:cb descriptor:cd]; MPSMatrixMultiplication *g=[[MPSMatrixMultiplication alloc]initWithDevice:d resultRows:M resultColumns:P interiorColumns:K]; id<MTLCommandBuffer>x=[q commandBuffer]; [g encodeToCommandBuffer:x leftMatrix:ma rightMatrix:mb resultMatrix:mc]; double t=now(); [x commit]; [x waitUntilCompleted]; return now()-t; }
int main(int argc,char**argv){@autoreleasepool{if(argc!=4){fprintf(stderr,"usage: %s M K N\n",argv[0]);return 2;} M=atoi(argv[1]);K=atoi(argv[2]);P=atoi(argv[3]); if(M%32||K%32||P%32){fprintf(stderr,"dimensions must be multiples of 32\n");return 2;} size_t as=(size_t)M*K,bs=(size_t)K*P,cs=(size_t)M*P; A=malloc(as*4);B=malloc(bs*4);C=malloc(cs*4);L=calloc(as,4);R=calloc(bs,4);ref=malloc(cs*4); srand(7);for(size_t i=0;i<as;i++)A[i]=(rand()&1)?1:-1;for(size_t i=0;i<bs;i++)B[i]=(rand()&1)?1:-1; cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,M,P,K,1,A,K,B,P,0,ref,P);pack(); double ta=accel(),tg=metal(); printf("M,K,N,accelerate_s,gpu_s,amx1_s,amx2_s,amx4_s,error\n"); double tx[3]; for(int z=0;z<3;z++){memset(C,0,cs*4);tx[z]=amx_run(z+1); double err=0;for(size_t i=0;i<cs;i++)err=fmax(err,fabs(C[i]-ref[i])); if(err>0){fprintf(stderr,"AMX error %.3g\n",err);return 1;}} printf("%d,%d,%d,%.6f,%.6f,%.6f,%.6f,%.6f,0\n",M,K,P,ta,tg,tx[0],tx[1],tx[2]);free(A);free(B);free(C);free(L);free(R);free(ref);}}
