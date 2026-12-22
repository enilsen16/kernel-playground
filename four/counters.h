// Private read-only IOReport interface. Counter names vary with macOS and SoC.
#import <Foundation/Foundation.h>
extern CFDictionaryRef IOReportCopyChannelsInGroup(CFStringRef, CFStringRef, uint64_t, uint64_t, uint64_t);
extern CFTypeRef IOReportCreateSubscription(void *, CFMutableDictionaryRef, CFMutableDictionaryRef *, uint64_t, CFTypeRef);
extern CFDictionaryRef IOReportCreateSamples(CFTypeRef, CFMutableDictionaryRef, CFTypeRef);
extern CFDictionaryRef IOReportCreateSamplesDelta(CFDictionaryRef, CFDictionaryRef, CFTypeRef);
extern CFStringRef IOReportChannelGetChannelName(CFDictionaryRef);
extern CFStringRef IOReportChannelGetUnitLabel(CFDictionaryRef);
extern int64_t IOReportSimpleGetIntegerValue(CFDictionaryRef, int);

typedef struct {
    CFTypeRef subscription;
    CFMutableDictionaryRef channels;
    CFDictionaryRef last;
} Meter;

static Meter meter(CFStringRef group) {
    Meter m = {0};
    CFDictionaryRef raw = IOReportCopyChannelsInGroup(group,NULL,0,0,0);
    CHECK(raw, @"Missing group %@",group);
    m.channels = CFDictionaryCreateMutableCopy(NULL,0,raw);
    CFRelease(raw);
    CFMutableDictionaryRef subscribed = NULL;
    m.subscription = IOReportCreateSubscription(NULL,m.channels,&subscribed,0,NULL);
    CHECK(m.subscription, @"Cannot subscribe to %@",group);
    if (subscribed) CFRelease(subscribed);
    return m;
}

static NSDictionary *sample(Meter *m) {
    CFDictionaryRef current = IOReportCreateSamples(m->subscription,m->channels,NULL);
    CHECK(current, @"No sample");
    CFDictionaryRef previous = m->last;
    m->last = current;
    if (!previous) return nil;
    NSDictionary *delta = CFBridgingRelease(IOReportCreateSamplesDelta(previous,current,NULL));
    CFRelease(previous);
    NSMutableDictionary *values = [NSMutableDictionary dictionary];
    for (NSDictionary *channel in delta[@"IOReportChannels"]) {
        CFDictionaryRef c = (__bridge CFDictionaryRef)channel;
        NSString *name = (__bridge NSString *)IOReportChannelGetChannelName(c);
        NSString *unit = (__bridge NSString *)IOReportChannelGetUnitLabel(c);
        double scale = [unit isEqual:@"nJ"] ? 1e-9 : [unit isEqual:@"mJ"] ? 1e-3 :
                       [unit isEqual:@"B"] ? 1 : 0;
        if (scale && name) values[name] = @(scale*IOReportSimpleGetIntegerValue(c,0));
    }
    return values;
}
