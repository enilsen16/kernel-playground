#import <CoreML/CoreML.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import "kernels.h"
#include <stdatomic.h>
#include <unistd.h>

#define CHECK(test, ...) do { if (!(test)) { NSLog(__VA_ARGS__); exit(1); } } while (0)
#import "counters.h"

static id<MTLCommandQueue> queue;
static MPSMatrixMultiplication *gemm;
static MPSMatrix *ga, *gb, *gc;
static MLModel *model;
static id<MLFeatureProvider> input;
static NSString *outputName;
static int width;
static bool shared;
static MLPredictionOptions *options;

static MLMultiArray *surface(bool fill) {
    CVPixelBufferRef buffer = NULL;
    NSDictionary *attrs = @{(__bridge NSString *)kCVPixelBufferIOSurfacePropertiesKey:@{}};
    CVReturn status = CVPixelBufferCreate(NULL,width,N,kCVPixelFormatType_OneComponent16Half,
                                          (__bridge CFDictionaryRef)attrs,&buffer);
    CHECK(status==kCVReturnSuccess, @"Pixel buffer %d",status);
    if (fill) {
        CHECK(!CVPixelBufferLockBaseAddress(buffer,0), @"Input lock");
        _Float16 *p=CVPixelBufferGetBaseAddress(buffer);
        size_t stride=CVPixelBufferGetBytesPerRow(buffer)/sizeof(*p);
        for (int k=0; k<N; k++)
            for (int i=0; i<width; i++) p[k*stride+i]=a[(i%N)*N+k];
        CVPixelBufferUnlockBaseAddress(buffer,0);
    }
    MLMultiArray *array=[[MLMultiArray alloc] initWithPixelBuffer:buffer shape:@[@1,@(N),@1,@(width)]];
    CVPixelBufferRelease(buffer);
    return array;
}

static void newOutput(void) {
    options=[MLPredictionOptions new];
    options.outputBackings=@{outputName:surface(false)};
}

static MPSMatrix *matrix(id<MTLDevice> device, float *src) {
    MPSMatrixDescriptor *d = [MPSMatrixDescriptor matrixDescriptorWithRows:N columns:N
        rowBytes:N*sizeof(float) dataType:MPSDataTypeFloat32];
    id<MTLBuffer> buf = [device newBufferWithLength:sizeof(a) options:MTLResourceStorageModeShared];
    if (src) memcpy(buf.contents,src,sizeof(a));
    return [[MPSMatrix alloc] initWithBuffer:buf descriptor:d];
}

static void setup(void) {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    CHECK(device && [device.name isEqual:@"Apple M1 Max"], @"Requires M1 Max, found %@", device.name);
    queue = [device newCommandQueue];
    ga = matrix(device,a);
    gb = matrix(device,b);
    gc = matrix(device,NULL);
    gemm = [[MPSMatrixMultiplication alloc] initWithDevice:device resultRows:N resultColumns:N interiorColumns:N];

    NSError *error = nil;
    NSURL *url = [MLModel compileModelAtURL:[NSURL fileURLWithPath:@"product.mlpackage"] error:&error];
    CHECK(url, @"Compile failed %@",error);
    MLModelConfiguration *config = [MLModelConfiguration new];
    config.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
    model = [MLModel modelWithContentsOfURL:url configuration:config error:&error];
    CHECK(model, @"Model load failed %@",error);
    outputName = model.modelDescription.outputDescriptionsByName.allKeys.firstObject;
    width = model.modelDescription.inputDescriptionsByName[@"x"].multiArrayConstraint.shape.lastObject.intValue;
    CHECK(width>=N && width%N==0, @"Invalid width %d",width);
    MLMultiArray *x = [[MLMultiArray alloc] initWithShape:@[@1,@(N),@1,@(width)]
        dataType:MLMultiArrayDataTypeFloat16 error:&error];
    CHECK(x, @"Input allocation %@", error);
    _Float16 *p = x.dataPointer;
    for (int i=0; i<width; i++)
        for (int k=0; k<N; k++) p[k*width+i]=a[(i%N)*N+k];
    if (shared) {
        x=surface(true);
        newOutput();
    }
    input = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"x":x} error:&error];
    CHECK(input, @"Input error %@", error);
    NSLog(@"%@, macOS %@",device.name,NSProcessInfo.processInfo.operatingSystemVersionString);
}

static void gpu(void) {
    id<MTLCommandBuffer> cmd = [queue commandBuffer];
    for (int i=0; i<8; i++)
        [gemm encodeToCommandBuffer:cmd leftMatrix:ga rightMatrix:gb resultMatrix:gc];
    [cmd commit];
    [cmd waitUntilCompleted];
    CHECK(cmd.status==MTLCommandBufferStatusCompleted, @"GPU %@",cmd.error);
}

static MLMultiArray *ane(void) {
    NSError *error = nil;
    id<MLFeatureProvider> y = shared ?
        [model predictionFromFeatures:input options:options error:&error] :
        [model predictionFromFeatures:input error:&error];
    MLMultiArray *result = [y featureValueForName:outputName].multiArrayValue;
    CHECK(result && result.count==width*N && result.dataType==MLMultiArrayDataTypeFloat16, @"Core ML %@",error);
    CHECK(!shared || result==options.outputBackings[outputName], @"Backing declined");
    return result;
}

static void verify(float *out, const char *name) {
    for (int i=0; i<NN; ++i)
        CHECK(out[i]==ref[i], @"%s mismatch at %d: %g vs %g", name,i,out[i],ref[i]);
    NSLog(@"%s passed", name);
}

static void load(const char *name, float *data) {
    FILE *fp = fopen(name,"rb");
    CHECK(fp && fread(data,sizeof(float),NN,fp)==NN, @"Cannot read %s",name);
    fclose(fp);
}

#import "trials.h"
#import "diagnose.h"
int main(int argc, char **argv) { @autoreleasepool {
    load("a",a); load("b",b); load("ref",ref);
    pack();
    float *out = malloc(sizeof(a));
    neon(out); verify(out,"NEON");
    memset(out,0,sizeof(a));
    amx(out); verify(out,"AMX");
    bool optimized = argc==2 && !strcmp(argv[1],"optimized");
    shared = optimized || (argc==2 && !strcmp(argv[1],"shared"));
    setup();
    CHECK(!optimized || width==8*N, @"Optimized sweep requires batch 8");
    gpu(); verify(gc.data.contents,"Metal");
    MLMultiArray *y = ane();
    _Float16 *p = y.dataPointer;
    int cs = y.strides[1].intValue, ws = y.strides[3].intValue;
    bool extended = argc==2 && !strcmp(argv[1],"depth");
    if (extended) load("model_ref",ref);
    for (int offset=0; offset<width; offset+=N) {
        for (int i=0; i<N; i++)
            for (int j=0; j<N; j++) out[i*N+j]=p[j*cs+(offset+i)*ws];
        verify(out,"Core ML");
    }
    if (extended) load("ref",ref);
    if (shared) newOutput(); // avoid timing with the checked buffer locked
    free(out);
    if (optimized) trials(false);
    else if (argc==2 && !strcmp(argv[1],"sweep")) contention_sweep();
    else if (argc==2 && !strcmp(argv[1],"long")) long_size_sweep();
    else if (argc==2 && !strcmp(argv[1],"diagnose")) diagnose(false);
    else if (shared || (argc==2 && !strcmp(argv[1],"depth"))) diagnose(true);
    else trials(argc>1);
}}
