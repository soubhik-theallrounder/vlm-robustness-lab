#include <stdint.h>
#include <math.h>
/* faithful port of the page's mulberry32-style rng + Box-Muller gauss */
typedef struct { uint32_t a; } RNG;
static inline double nextd(RNG *s){
    s->a = (uint32_t)(s->a + 0x6D2B79F5u);
    uint32_t t = (uint32_t)((int32_t)(s->a ^ (s->a >> 15)) * (int32_t)(1u | s->a));
    t = (uint32_t)(t + (uint32_t)((int32_t)(t ^ (t >> 7)) * (int32_t)(61u | t))) ^ t;
    return (double)((t ^ (t >> 14))) / 4294967296.0;
}
void rand_fill(uint32_t seed, double *out, int n){
    RNG s; s.a = seed;
    for (int i=0;i<n;i++) out[i] = nextd(&s);
}
void gauss_fill(uint32_t seed, double *out, int n){
    RNG s; s.a = seed;
    for (int i=0;i<n;i++){
        double u = nextd(&s), v = nextd(&s);
        out[i] = sqrt(-2.0*log(u+1e-12))*cos(2.0*M_PI*v);
    }
}
