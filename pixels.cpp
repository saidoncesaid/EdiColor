// Optional CPU kernels for float Lab. Build with the command in README.md.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <thread>
#include <system_error>
#include <vector>

namespace {
using std::min;
using std::max;
inline float clamp(float x) { return min(1.f, max(0.f, x)); }

template<typename F>
void parallel(int n, int threads, F process) {
    threads = min({threads, max(1, n/70000), 32});
    std::vector<std::thread> workers;
    int begin = 0;
    try {
        for (int i=1; i<threads; ++i) {
            int end = int(int64_t(n)*i/threads);
            workers.emplace_back(process, begin, end);
            begin = end;
        }
    } catch (const std::system_error&) {
        // Finish the unassigned range on the caller if resources are scarce.
    }
    process(begin, n);
    for (auto& worker : workers) worker.join();
}

inline float xyz(float t) {
    return t > 6.f/29 ? t*t*t : (t - 16.f/116)*(108.f/841);
}

struct Gamma {
    uint8_t values[65536];
    Gamma() {
        for (int i=0; i<65536; ++i) {
            double v = i/65535.;
            values[i] = std::lround(255*(v <= .0031308 ? 12.92*v : 1.055*std::pow(v,1./2.4)-.055));
        }
    }
};
const Gamma gamma8;
}

inline int index16(float v) { return int(clamp(v)*65535.f + .5f) & 65535; }

extern "C" void render(int n, int threads, const uint8_t* light, const float* a,
                       const float* b, uint8_t* rgb) {
    parallel(n, threads, [=](int start, int end) {
        // D65 white point folded into the XYZ to linear sRGB matrix.
        // Separate the gathers from the arithmetic so the latter vectorizes.
        constexpr int block = 256;
        alignas(64) int r[block], g[block], bidx[block];
        for (int pos=start; pos<end; pos+=block) {
          int count = min(block,end-pos);
          #pragma omp simd
          for (int j=0; j<count; ++j) {
            int i = pos+j;
            float fy = light[i]*(100.f/(255*116)) + 16.f/116;
            float x = xyz(fy + a[i]*.002f);
            float y = xyz(fy);
            float z = xyz(fy - b[i]*.005f);
            r[j] = index16(3.240479f*.950456f*x - 1.53715f*y - .498535f*1.088754f*z);
            g[j] = index16(-.969256f*.950456f*x + 1.875991f*y + .041556f*1.088754f*z);
            bidx[j] = index16(.055648f*.950456f*x - .204043f*y + 1.057311f*1.088754f*z);
          }
          for (int j=0; j<count; ++j) {
            rgb[3*(pos+j)] = gamma8.values[r[j]];
            rgb[3*(pos+j)+1] = gamma8.values[g[j]];
            rgb[3*(pos+j)+2] = gamma8.values[bidx[j]];
          }
        }
    });
}

extern "C" void correct(int n, int threads, const float* light, const float* base,
                        const float* anchor, const float* slope, const float* contrast,
                        const float* low, const float* high, float* out) {
    parallel(n, threads, [=](int start, int end) {
        #pragma omp simd
        for (int i=start; i<end; ++i) {
            float detail = (light[i]-anchor[i])*clamp((contrast[i]-4)*.25f);
            float x = slope[2*i]*detail, y = slope[2*i+1]*detail;
            float gain = min(1.f, 8.f/std::sqrt(max(1e-12f,x*x+y*y)));
            float a = base[2*i], b = base[2*i+1];
            float u = std::fmax(low[2*i], std::fmin(high[2*i], a+x*gain));
            float v = std::fmax(low[2*i+1], std::fmin(high[2*i+1], b+y*gain));
            float energy = a*a+b*b, current = std::sqrt(u*u+v*v);
            float guard = .7f*clamp((energy-400)/276)*clamp((2025-energy)/800);
            float scale = 1-guard*max(current-std::sqrt(energy),0.f)/max(current,1e-6f);
            out[2*i] = u*scale;
            out[2*i+1] = v*scale;
        }
    });
}

extern "C" void neutral(int n, int threads, const float* light, float* ab, float da, float db) {
    parallel(n, threads, [=](int start, int end) {
        #pragma omp simd
        for (int i=start; i<end; ++i) {
            float a = ab[2*i], b = ab[2*i+1], c = std::sqrt(a*a+b*b);
            float weight = clamp((30-c)/18);
            float lo = clamp((b-.466308f*a)/(max(a,0.f)*.111043f+1e-6f));
            float hi = clamp((a+.267949f*b)/(max(b,0.f)*.091622f+1e-6f));
            float gain = .5f*lo*hi*clamp((20-c)/6)*(.78f+.22f*clamp((light[i]-75)/15));
            ab[2*i] = a-da*weight-gain*a;
            ab[2*i+1] = b-db*weight-gain*b;
        }
    });
}
