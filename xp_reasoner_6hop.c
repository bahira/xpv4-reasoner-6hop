#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <immintrin.h>
#include <omp.h>

#define D_DIM 64
#define CHUNK_SZ 16
#define PAGE_CHUNKS 16
#define PAGE_SZ 256

static inline double now_ms(void){ struct timespec ts; clock_gettime(CLOCK_MONOTONIC,&ts); return ts.tv_sec*1000.0+ts.tv_nsec*1e-6; }
static inline uint64_t splitmix64(uint64_t *x){ uint64_t z=(*x+=0x9e3779b97f4a7c15ULL); z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL; z=(z^(z>>27))*0x94d049bb133111ebULL; return z^(z>>31); }
static inline float rand_uniform(uint64_t *s){ return (float)((splitmix64(s)>>40)*(1.0/16777216.0)); }
static inline float rand_normal(uint64_t *s){ float u1=rand_uniform(s); if(u1<1e-7f)u1=1e-7f; return sqrtf(-2.0f*logf(u1))*cosf(6.283185307f*rand_uniform(s)); }
static void *aligned_alloc64(size_t b){ void *p=NULL; if(posix_memalign(&p,64,b)!=0)return NULL; memset(p,0,b); return p; }
static inline int8_t clamp_i8(int v){ return v<-127?-127:(v>127?127:(int8_t)v); }

static inline float avx2_hsum_ps(__m256 v){
    __m128 lo=_mm256_castps256_ps128(v), hi=_mm256_extractf128_ps(v,1);
    lo=_mm_add_ps(lo,hi); __m128 shuf=_mm_movehdup_ps(lo), sums=_mm_add_ps(lo,shuf);
    shuf=_mm_movehl_ps(shuf,sums); return _mm_cvtss_f32(_mm_add_ss(sums,shuf));
}
static inline int32_t avx2_hsum_epi32(__m256i v){
    __m128i lo=_mm256_castsi256_si128(v), hi=_mm256_extracti128_si256(v,1);
    lo=_mm_add_epi32(lo,hi); lo=_mm_add_epi32(lo,_mm_shuffle_epi32(lo,_MM_SHUFFLE(1,0,3,2)));
    lo=_mm_add_epi32(lo,_mm_shuffle_epi32(lo,_MM_SHUFFLE(2,3,0,1))); return _mm_cvtsi128_si32(lo);
}
static inline float dot64_fp32(const float *a, const float *b){
    __m256 a0=_mm256_setzero_ps(), a1=_mm256_setzero_ps();
    for(int d=0;d<64;d+=16){
        a0=_mm256_fmadd_ps(_mm256_loadu_ps(a+d),_mm256_loadu_ps(b+d),a0);
        a1=_mm256_fmadd_ps(_mm256_loadu_ps(a+d+8),_mm256_loadu_ps(b+d+8),a1);
    }
    return avx2_hsum_ps(_mm256_add_ps(a0,a1));
}
static inline int32_t avx2_box_ub_dot(const __m256i q0,const __m256i q1,const __m256i q2,const __m256i q3,const __m256i n0,const __m256i n1,const int8_t *L,const int8_t *U){
    __m256i l0=_mm256_load_si256((const __m256i*)L), u0=_mm256_load_si256((const __m256i*)U), b0=_mm256_blendv_epi8(u0,l0,n0);
    __m256i l1=_mm256_load_si256((const __m256i*)(L+32)), u1=_mm256_load_si256((const __m256i*)(U+32)), b1=_mm256_blendv_epi8(u1,l1,n1);
    __m256i acc=_mm256_madd_epi16(q0,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(b0)));
    acc=_mm256_add_epi32(acc,_mm256_madd_epi16(q1,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(b0,1))));
    acc=_mm256_add_epi32(acc,_mm256_madd_epi16(q2,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(b1))));
    acc=_mm256_add_epi32(acc,_mm256_madd_epi16(q3,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(b1,1))));
    return avx2_hsum_epi32(acc);
}
static inline int32_t avx2_i8_dot(const __m256i q0,const __m256i q1,const __m256i q2,const __m256i q3,const int8_t *k){
    __m256i k0=_mm256_loadu_si256((const __m256i*)k), k1=_mm256_loadu_si256((const __m256i*)(k+32));
    __m256i acc=_mm256_madd_epi16(q0,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k0)));
    acc=_mm256_add_epi32(acc,_mm256_madd_epi16(q1,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k0,1))));
    acc=_mm256_add_epi32(acc,_mm256_madd_epi16(q2,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k1))));
    acc=_mm256_add_epi32(acc,_mm256_madd_epi16(q3,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k1,1))));
    return avx2_hsum_epi32(acc);
}
static inline __m128i avx2_i8_dot4(const __m256i q0,const __m256i q1,const __m256i q2,const __m256i q3,const int8_t *k){
    __m256i a0,a1,a2,a3;
    { __m256i k0=_mm256_load_si256((const __m256i*)(k)), k1=_mm256_load_si256((const __m256i*)(k+32));
      a0=_mm256_madd_epi16(q0,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k0)));
      a0=_mm256_add_epi32(a0,_mm256_madd_epi16(q1,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k0,1))));
      a0=_mm256_add_epi32(a0,_mm256_madd_epi16(q2,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k1))));
      a0=_mm256_add_epi32(a0,_mm256_madd_epi16(q3,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k1,1)))); }
    { __m256i k0=_mm256_load_si256((const __m256i*)(k+64)), k1=_mm256_load_si256((const __m256i*)(k+96));
      a1=_mm256_madd_epi16(q0,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k0)));
      a1=_mm256_add_epi32(a1,_mm256_madd_epi16(q1,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k0,1))));
      a1=_mm256_add_epi32(a1,_mm256_madd_epi16(q2,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k1))));
      a1=_mm256_add_epi32(a1,_mm256_madd_epi16(q3,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k1,1)))); }
    { __m256i k0=_mm256_load_si256((const __m256i*)(k+128)), k1=_mm256_load_si256((const __m256i*)(k+160));
      a2=_mm256_madd_epi16(q0,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k0)));
      a2=_mm256_add_epi32(a2,_mm256_madd_epi16(q1,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k0,1))));
      a2=_mm256_add_epi32(a2,_mm256_madd_epi16(q2,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k1))));
      a2=_mm256_add_epi32(a2,_mm256_madd_epi16(q3,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k1,1)))); }
    { __m256i k0=_mm256_load_si256((const __m256i*)(k+192)), k1=_mm256_load_si256((const __m256i*)(k+224));
      a3=_mm256_madd_epi16(q0,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k0)));
      a3=_mm256_add_epi32(a3,_mm256_madd_epi16(q1,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k0,1))));
      a3=_mm256_add_epi32(a3,_mm256_madd_epi16(q2,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k1))));
      a3=_mm256_add_epi32(a3,_mm256_madd_epi16(q3,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k1,1)))); }
    __m256i h01=_mm256_hadd_epi32(a0,a1), h23=_mm256_hadd_epi32(a2,a3), h=_mm256_hadd_epi32(h01,h23);
    return _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h,1));
}
static inline __m256 fast_exp256_ps(__m256 x){
    x=_mm256_max_ps(x,_mm256_set1_ps(-87.0f));
    const __m256 log2e=_mm256_set1_ps(1.44269504088896341f), c1=_mm256_set1_ps(0.693359375f), c2=_mm256_set1_ps(-2.12194440e-4f);
    __m256 fx=_mm256_round_ps(_mm256_mul_ps(x,log2e),_MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC);
    x=_mm256_fnmadd_ps(fx,c2,_mm256_fnmadd_ps(fx,c1,x));
    __m256 y=_mm256_set1_ps(1.9875691500E-4f);
    y=_mm256_fmadd_ps(y,x,_mm256_set1_ps(1.3981999507E-3f));
    y=_mm256_fmadd_ps(y,x,_mm256_set1_ps(8.3334519073E-3f));
    y=_mm256_fmadd_ps(y,x,_mm256_set1_ps(4.1665795894E-2f));
    y=_mm256_fmadd_ps(y,x,_mm256_set1_ps(1.6666665459E-1f));
    y=_mm256_fmadd_ps(y,x,_mm256_set1_ps(5.0000001201E-1f));
    y=_mm256_fmadd_ps(y,_mm256_mul_ps(x,x),x);
    y=_mm256_add_ps(y,_mm256_set1_ps(1.0f));
    __m256i emm0=_mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(fx),_mm256_set1_epi32(127)),23);
    return _mm256_mul_ps(y,_mm256_castsi256_ps(emm0));
}
static inline void avx2_accum_i8(float *acc,const int8_t *v,float sw_f){
    __m256 sw=_mm256_set1_ps(sw_f);
    for(int d=0;d<64;d+=16){
        __m128i vi=_mm_loadu_si128((const __m128i*)(v+d));
        _mm256_storeu_ps(acc+d,  _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vi)),sw,_mm256_loadu_ps(acc+d)));
        _mm256_storeu_ps(acc+d+8,_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(vi,8))),sw,_mm256_loadu_ps(acc+d+8)));
    }
}
static inline void avx2_scale_accum_i8(float *acc,float al_f,const int8_t *v,float sw_f){
    __m256 al=_mm256_set1_ps(al_f), sw=_mm256_set1_ps(sw_f);
    for(int d=0;d<64;d+=16){
        __m128i vi=_mm_loadu_si128((const __m128i*)(v+d));
        _mm256_storeu_ps(acc+d,  _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vi)),sw,_mm256_mul_ps(_mm256_loadu_ps(acc+d),al)));
        _mm256_storeu_ps(acc+d+8,_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(vi,8))),sw,_mm256_mul_ps(_mm256_loadu_ps(acc+d+8),al)));
    }
}

typedef struct { int16_t q_i16[D_DIM]; float qs, q_l2, q_l1_err; __m256i q0,q1,q2,q3,neg_lo,neg_hi; } PreparedQ;
static void prepare_q(const float *Q, PreparedQ *pq){
    float amax=1e-12f, n2=0; for(int d=0;d<D_DIM;d++){float a=fabsf(Q[d]); if(a>amax)amax=a; n2+=Q[d]*Q[d];}
    pq->q_l2=sqrtf(n2); float qs=amax/32767.0f, inv=32767.0f/amax, l1=0; int8_t nb[64];
    for(int d=0;d<D_DIM;d++){int v=(int)lrintf(Q[d]*inv); if(v>32767)v=32767; if(v<-32767)v=-32767; pq->q_i16[d]=(int16_t)v; nb[d]=(v<0)?-1:0; l1+=fabsf(Q[d]-v*qs);}
    pq->qs=qs; pq->q_l1_err=l1;
    pq->q0=_mm256_loadu_si256((const __m256i*)pq->q_i16); pq->q1=_mm256_loadu_si256((const __m256i*)(pq->q_i16+16));
    pq->q2=_mm256_loadu_si256((const __m256i*)(pq->q_i16+32)); pq->q3=_mm256_loadu_si256((const __m256i*)(pq->q_i16+48));
    pq->neg_lo=_mm256_loadu_si256((const __m256i*)nb); pq->neg_hi=_mm256_loadu_si256((const __m256i*)(nb+32));
}


typedef struct __attribute__((aligned(64))) {
    int8_t L_q[64], U_q[64], k_mean_i8[64], v_mean_i8[64];
    float scale, k_sc, v_sc, radius;
} ReasonPage;

typedef struct {
    int N, M2, P;
    ReasonPage *pages;
    int8_t *C_L_q, *C_U_q, *k_l2_i8, *v_l2_i8, *k_i8, *v_i8;
    float *C_scale, *k_l2_sc, *v_l2_sc, *C_radius, *k_sc, *v_sc;
} GraphBrain;

static void make_norm8_vec(uint64_t seed, float *v){
    uint64_t rng = seed; float n2=0;
    for(int d=0;d<64;d++){ v[d]=rand_normal(&rng); n2+=v[d]*v[d]; }
    float sc = 8.0f/sqrtf(n2);
    for(int d=0;d<64;d++) v[d]*=sc;
}

static void build_graph_1m(int N, const int *edge_pos, float nodes[7][64], float **out_Kl2, float **out_Vl2, GraphBrain *gb){
    float *K = aligned_alloc64((size_t)N*64*4), *V = aligned_alloc64((size_t)N*64*4);
    int M2 = N/16, P = N/256;
    float *Kl2 = aligned_alloc64((size_t)M2*64*4), *Vl2 = aligned_alloc64((size_t)M2*64*4);

    #pragma omp parallel
    {
        uint64_t rng = 9001ULL + (uint64_t)omp_get_thread_num()*0x9e3779b97f4a7c15ULL;
        float bk[64], bv[64];
        #pragma omp for schedule(static)
        for(int g=0;g<M2;g++){
            for(int d=0;d<64;d++){bk[d]=rand_normal(&rng); bv[d]=rand_normal(&rng);}
            for(int i=0;i<16;i++){
                int t=g*16+i; float nk=0, nv=0;
                for(int d=0;d<64;d++){
                    K[t*64+d]=bk[d]+0.03f*rand_normal(&rng); nk+=K[t*64+d]*K[t*64+d];
                    V[t*64+d]=bv[d]+0.03f*rand_normal(&rng); nv+=V[t*64+d]*V[t*64+d];
                }
                float sk=8.0f/sqrtf(nk), sv=8.0f/sqrtf(nv);
                for(int d=0;d<64;d++){ K[t*64+d]*=sk; V[t*64+d]*=sv; }
            }
        }
    }
    for(int s=0;s<7;s++) make_norm8_vec(888800ULL + s*131ULL, nodes[s]);
    for(int e=0;e<6;e++){
        memcpy(&K[edge_pos[e]*64], nodes[e], 256);
        memcpy(&V[edge_pos[e]*64], nodes[e+1], 256);
    }

    gb->N=N; gb->M2=M2; gb->P=P;
    gb->pages=aligned_alloc64((size_t)P*sizeof(ReasonPage));
    gb->C_L_q=aligned_alloc64((size_t)M2*64); gb->C_U_q=aligned_alloc64((size_t)M2*64); gb->C_scale=aligned_alloc64((size_t)M2*4);
    gb->k_l2_i8=aligned_alloc64((size_t)M2*64); gb->v_l2_i8=aligned_alloc64((size_t)M2*64);
    gb->k_l2_sc=aligned_alloc64((size_t)M2*4); gb->v_l2_sc=aligned_alloc64((size_t)M2*4); gb->C_radius=aligned_alloc64((size_t)M2*4);
    gb->k_i8=aligned_alloc64((size_t)N*64); gb->v_i8=aligned_alloc64((size_t)N*64);
    gb->k_sc=aligned_alloc64((size_t)M2*4); gb->v_sc=aligned_alloc64((size_t)M2*4);

    #pragma omp parallel for schedule(static)
    for(int p=0;p<P;p++){
        float pm[64],pM[64],pkm[64]={0},pvm[64]={0}; for(int d=0;d<64;d++){pm[d]=1e30f;pM[d]=-1e30f;}
        for(int pc=0;pc<16;pc++){
            int g=p*16+pc; float cm[64],cM[64],sk[64]={0},sv[64]={0},va=1e-12f;
            for(int d=0;d<64;d++){cm[d]=1e30f;cM[d]=-1e30f;}
            for(int i=0;i<16;i++){int t=g*16+i;for(int d=0;d<64;d++){float kv=K[t*64+d],vv=V[t*64+d];if(kv<cm[d])cm[d]=kv;if(kv>cM[d])cM[d]=kv;if(fabsf(vv)>va)va=fabsf(vv);sk[d]+=kv;sv[d]+=vv;}}
            float ca=1e-12f;for(int d=0;d<64;d++){if(cm[d]<pm[d])pm[d]=cm[d];if(cM[d]>pM[d])pM[d]=cM[d];float a=fabsf(cm[d])>fabsf(cM[d])?fabsf(cm[d]):fabsf(cM[d]);if(a>ca)ca=a;}
            float csc=ca/127.0f,ic=127.0f/ca,vsc=va/127.0f,iv=127.0f/va;
            gb->C_scale[g]=csc; gb->k_sc[g]=csc; gb->v_sc[g]=vsc;
            for(int d=0;d<64;d++){gb->C_L_q[g*64+d]=clamp_i8((int)floorf(cm[d]*ic));gb->C_U_q[g*64+d]=clamp_i8((int)ceilf(cM[d]*ic));}
            for(int i=0;i<16;i++){int t=g*16+i;for(int d=0;d<64;d++){gb->k_i8[t*64+d]=clamp_i8((int)lrintf(K[t*64+d]*ic));gb->v_i8[t*64+d]=clamp_i8((int)lrintf(V[t*64+d]*iv));}}
            float ka=1e-12f,va2=1e-12f;for(int d=0;d<64;d++){sk[d]*=0.0625f;sv[d]*=0.0625f;Kl2[g*64+d]=sk[d];Vl2[g*64+d]=sv[d];pkm[d]+=sk[d];pvm[d]+=sv[d];if(fabsf(sk[d])>ka)ka=fabsf(sk[d]);if(fabsf(sv[d])>va2)va2=fabsf(sv[d]);}
            float k2=ka/127.0f,v2=va2/127.0f,ik2=127.0f/ka,iv2=127.0f/va2,qm[64]; gb->k_l2_sc[g]=k2; gb->v_l2_sc[g]=v2;
            for(int d=0;d<64;d++){int8_t qv=clamp_i8((int)lrintf(sk[d]*ik2));gb->k_l2_i8[g*64+d]=qv;qm[d]=qv*k2;gb->v_l2_i8[g*64+d]=clamp_i8((int)lrintf(sv[d]*iv2));}
            float mr=0;for(int i=0;i<16;i++){int t=g*16+i;float r=0;for(int d=0;d<64;d++){float df=K[t*64+d]-qm[d];r+=df*df;}if(r>mr)mr=r;} gb->C_radius[g]=sqrtf(mr);
        }
        ReasonPage *sp=&gb->pages[p];
        float pa=1e-12f;for(int d=0;d<64;d++){float a=fabsf(pm[d])>fabsf(pM[d])?fabsf(pm[d]):fabsf(pM[d]);if(a>pa)pa=a;}
        float psc=pa/127.0f,ip=127.0f/pa; sp->scale=psc;
        for(int d=0;d<64;d++){sp->L_q[d]=clamp_i8((int)floorf(pm[d]*ip));sp->U_q[d]=clamp_i8((int)ceilf(pM[d]*ip));}
        float pka=1e-12f,pva=1e-12f;for(int d=0;d<64;d++){pkm[d]*=0.0625f;pvm[d]*=0.0625f;if(fabsf(pkm[d])>pka)pka=fabsf(pkm[d]);if(fabsf(pvm[d])>pva)pva=fabsf(pvm[d]);}
        float pksc=pka/127.0f,pvsc=pva/127.0f,ipk=127.0f/pka,ipv=127.0f/pva,pqm[64]; sp->k_sc=pksc; sp->v_sc=pvsc;
        for(int d=0;d<64;d++){int8_t qv=clamp_i8((int)lrintf(pkm[d]*ipk));sp->k_mean_i8[d]=qv;pqm[d]=qv*pksc;sp->v_mean_i8[d]=clamp_i8((int)lrintf(pvm[d]*ipv));}
        float mr=0;for(int i=0;i<256;i++){int t=p*256+i;float r=0;for(int d=0;d<64;d++){float df=K[t*64+d]-pqm[d];r+=df*df;}if(r>mr)mr=r;} sp->radius=sqrtf(mr);
    }
    *out_Kl2=Kl2; *out_Vl2=Vl2; free(K); free(V);
}

static void hop_xpv4(const GraphBrain *gb, const float *Q, float beta, float *out_next, int *out_arg, int *out_ck){
    PreparedQ pq; prepare_q(Q, &pq);
    const float base_mult=pq.qs*0.125f*beta, q_err_slack=pq.q_l1_err*127.0f*0.125f*beta, q_ball_mult=pq.q_l2*0.125f*beta;
    const float ln16=2.772588722f, ln256=5.545177444f, delta_cut=5.5f;
    int P=gb->P, mt=omp_get_max_threads();
    float *page_ub=alloca((size_t)P*4), *page_l3=alloca((size_t)P*4);
    int *tti=alloca((size_t)mt*8*4); float *ttv=alloca((size_t)mt*8*4);
    float *tm=alloca((size_t)mt*4), *tl0m=alloca((size_t)mt*4); double *tl=alloca((size_t)mt*8); int *tl0a=alloca((size_t)mt*4);
    float *tacc=aligned_alloc64((size_t)mt*256);
    float m_best=-1e30f, thresh=0, thresh_l2=0, thresh_zero=0; int arg_best=0, ck=0;

    #pragma omp parallel reduction(+:ck)
    {
        int tid=omp_get_thread_num(), nthr=omp_get_num_threads();
        int *li=&tti[tid*8]; float *lv=&ttv[tid*8]; for(int k=0;k<8;k++){li[k]=0;lv[k]=-1e30f;}
        #pragma omp for schedule(static) nowait
        for(int p=0;p<P;p++){
            const ReasonPage *sp=&gb->pages[p]; float psc=sp->scale;
            float ub_box=(float)avx2_box_ub_dot(pq.q0,pq.q1,pq.q2,pq.q3,pq.neg_lo,pq.neg_hi,sp->L_q,sp->U_q)*base_mult*psc+q_err_slack*psc;
            float l3_s=(float)avx2_i8_dot(pq.q0,pq.q1,pq.q2,pq.q3,sp->k_mean_i8)*base_mult*sp->k_sc;
            page_l3[p]=l3_s;
            float ub_ball=l3_s+q_err_slack*sp->k_sc+q_ball_mult*sp->radius;
            float ub=(ub_box<ub_ball)?ub_box:ub_ball; page_ub[p]=ub;
            if(ub>lv[7]){int pos=7;while(pos>0&&ub>lv[pos-1]){lv[pos]=lv[pos-1];li[pos]=li[pos-1];pos--;}lv[pos]=ub;li[pos]=p;}
        }
        #pragma omp barrier
        #pragma omp single
        {
            int t8[8]={0}; float v8[8]; for(int k=0;k<8;k++)v8[k]=-1e30f;
            for(int t=0;t<nthr;t++)for(int k=0;k<8;k++){float u=ttv[t*8+k];int id=tti[t*8+k];if(u>v8[7]){int pos=7;while(pos>0&&u>v8[pos-1]){v8[pos]=v8[pos-1];t8[pos]=t8[pos-1];pos--;}v8[pos]=u;t8[pos]=id;}}
            for(int i=0;i<8;i++){int p=t8[i];if(p>=P)continue;for(int pc=0;pc<16;pc++){int g=p*16+pc;float csc=gb->C_scale[g];
                float ub_box=(float)avx2_box_ub_dot(pq.q0,pq.q1,pq.q2,pq.q3,pq.neg_lo,pq.neg_hi,&gb->C_L_q[g*64],&gb->C_U_q[g*64])*base_mult*csc+q_err_slack*csc;
                float l2_s=(float)avx2_i8_dot(pq.q0,pq.q1,pq.q2,pq.q3,&gb->k_l2_i8[g*64])*base_mult*gb->k_l2_sc[g];
                if((ub_box<l2_s+q_err_slack*gb->k_l2_sc[g]+q_ball_mult*gb->C_radius[g]?ub_box:l2_s+q_err_slack*gb->k_l2_sc[g]+q_ball_mult*gb->C_radius[g])<m_best-delta_cut)continue;
                for(int j=0;j<16;j++){int t=g*16+j;float s=(float)avx2_i8_dot(pq.q0,pq.q1,pq.q2,pq.q3,&gb->k_i8[t*64])*base_mult*csc;if(s>m_best){m_best=s;arg_best=t;}}}}
            thresh=m_best-delta_cut; thresh_l2=m_best-(delta_cut+7.0f); thresh_zero=m_best-21.0f;
        }
        float m=-1e30f, l0m=-1e30f; double l=0; int l0a=0; float acc[64]={0};
        #pragma omp for schedule(dynamic,32) nowait
        for(int p=0;p<P;p++){
            float pub=page_ub[p]; if(pub<thresh_zero)continue;
            if(pub<thresh_l2){const ReasonPage *sp=&gb->pages[p];float s=page_l3[p]+ln256;
                if(s>m){float al=(l==0)?0:expf(m-s);avx2_scale_accum_i8(acc,al,sp->v_mean_i8,sp->v_sc);l=l*al+1;m=s;}
                else{float w=expf(s-m);avx2_accum_i8(acc,sp->v_mean_i8,w*sp->v_sc);l+=w;} continue;}
            if(pub<thresh){for(int pc=0;pc<16;pc++){int g=p*16+pc;float s=(float)avx2_i8_dot(pq.q0,pq.q1,pq.q2,pq.q3,&gb->k_l2_i8[g*64])*base_mult*gb->k_l2_sc[g]+ln16;
                if(s>m){float al=(l==0)?0:expf(m-s);avx2_scale_accum_i8(acc,al,&gb->v_l2_i8[g*64],gb->v_l2_sc[g]);l=l*al+1;m=s;}
                else{float w=expf(s-m);avx2_accum_i8(acc,&gb->v_l2_i8[g*64],w*gb->v_l2_sc[g]);l+=w;}} continue;}
            for(int pc=0;pc<16;pc++){int g=p*16+pc;float csc=gb->C_scale[g];
                float ub_box=(float)avx2_box_ub_dot(pq.q0,pq.q1,pq.q2,pq.q3,pq.neg_lo,pq.neg_hi,&gb->C_L_q[g*64],&gb->C_U_q[g*64])*base_mult*csc+q_err_slack*csc;
                float l2_s=(float)avx2_i8_dot(pq.q0,pq.q1,pq.q2,pq.q3,&gb->k_l2_i8[g*64])*base_mult*gb->k_l2_sc[g];
                float ub_ball=l2_s+q_err_slack*gb->k_l2_sc[g]+q_ball_mult*gb->C_radius[g];
                if((ub_box<ub_ball?ub_box:ub_ball)<thresh){float s=l2_s+ln16;
                    if(s>m){float al=(l==0)?0:expf(m-s);avx2_scale_accum_i8(acc,al,&gb->v_l2_i8[g*64],gb->v_l2_sc[g]);l=l*al+1;m=s;}
                    else{float w=expf(s-m);avx2_accum_i8(acc,&gb->v_l2_i8[g*64],w*gb->v_l2_sc[g]);l+=w;}
                } else { ck++; __m256 sv=_mm256_set1_ps(base_mult*csc); int bt=g*16; float vsc=gb->v_sc[g];
                    __m128i d0=avx2_i8_dot4(pq.q0,pq.q1,pq.q2,pq.q3,&gb->k_i8[(bt+0)*64]);
                    __m128i d1=avx2_i8_dot4(pq.q0,pq.q1,pq.q2,pq.q3,&gb->k_i8[(bt+4)*64]);
                    __m128i d2=avx2_i8_dot4(pq.q0,pq.q1,pq.q2,pq.q3,&gb->k_i8[(bt+8)*64]);
                    __m128i d3=avx2_i8_dot4(pq.q0,pq.q1,pq.q2,pq.q3,&gb->k_i8[(bt+12)*64]);
                    __m256 s0=_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_set_m128i(d1,d0)),sv), s1=_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_set_m128i(d3,d2)),sv);
                    float sb[16] __attribute__((aligned(32))); _mm256_store_ps(sb,s0); _mm256_store_ps(sb+8,s1);
                    float cm=-1e30f; int ca=bt; for(int i=0;i<16;i++)if(sb[i]>cm){cm=sb[i];ca=bt+i;} if(cm>l0m){l0m=cm;l0a=ca;}
                    float nm=(cm>m)?cm:m; __m256 vm=_mm256_set1_ps(nm);
                    __m256 w0=fast_exp256_ps(_mm256_sub_ps(s0,vm)), w1=fast_exp256_ps(_mm256_sub_ps(s1,vm));
                    float wb[16] __attribute__((aligned(32))); _mm256_store_ps(wb,w0); _mm256_store_ps(wb+8,w1);
                    if(cm>m&&l>0.0){float al=expf(m-nm);__m256 val=_mm256_set1_ps(al);for(int d=0;d<64;d+=8)_mm256_storeu_ps(acc+d,_mm256_mul_ps(_mm256_loadu_ps(acc+d),val));l*=al;}
                    m=nm; l+=(double)avx2_hsum_ps(_mm256_add_ps(w0,w1));
                    for(int i=0;i<16;i++) avx2_accum_i8(acc,&gb->v_i8[(bt+i)*64],wb[i]*vsc);
                }
            }
        }
        tm[tid]=m; tl[tid]=l; tl0m[tid]=l0m; tl0a[tid]=l0a; memcpy(&tacc[tid*64],acc,256);
    }
    int nt=omp_get_max_threads(); float gm=-1e30f, g0m=m_best; int g0a=arg_best;
    for(int i=0;i<nt;i++){if(tl[i]>0&&tm[i]>gm)gm=tm[i]; if(tl0m[i]>g0m){g0m=tl0m[i];g0a=tl0a[i];}}
    double gl=0; float gacc[64]={0}; for(int i=0;i<nt;i++){if(tl[i]==0)continue;float w=expf(tm[i]-gm);gl+=tl[i]*w;for(int d=0;d<64;d++)gacc[d]+=w*tacc[i*64+d];}
    float il=(float)(1.0/gl), n2=0; for(int d=0;d<64;d++){out_next[d]=gacc[d]*il;n2+=out_next[d]*out_next[d];}
    float rn=8.0f/sqrtf(n2>1e-12f?n2:1e-12f); for(int d=0;d<64;d++)out_next[d]*=rn;
    *out_arg=g0a; *out_ck=ck; free(tacc);
}

static void hop_photon(const float *Kl2, const float *Vl2, int M2, const float *Q, float beta, float *out_next){
    float m=-1e30f; double l=0; float acc[64]={0};
    for(int g=0;g<M2;g++){
        float s=dot64_fp32(Q,&Kl2[g*64])*0.125f*beta; const float *vp=&Vl2[g*64];
        if(s>m){float al=(l==0)?0:expf(m-s);for(int d=0;d<64;d++)acc[d]=acc[d]*al+vp[d];l=l*al+1;m=s;}
        else{float w=expf(s-m);for(int d=0;d<64;d++)acc[d]+=w*vp[d];l+=w;}
    }
    float il=(float)(1.0/l), n2=0; for(int d=0;d<64;d++){out_next[d]=acc[d]*il;n2+=out_next[d]*out_next[d];}
    float rn=8.0f/sqrtf(n2>1e-12f?n2:1e-12f); for(int d=0;d<64;d++)out_next[d]*=rn;
}

static float cosine_sim(const float *a, const float *b){
    double dot=0,na=0,nb=0; for(int d=0;d<64;d++){dot+=(double)a[d]*b[d];na+=(double)a[d]*a[d];nb+=(double)b[d]*b[d];}
    return (float)(dot/(sqrt(na)*sqrt(nb)+1e-18));
}

int main(int argc, char **argv){
    int smoke = (argc > 1 && strcmp(argv[1], "smoke") == 0);
    int N = smoke ? 8192 : 1048576;
    float beta = getenv("BETA") ? (float)atof(getenv("BETA")) : 5.5f;
    int edge_pos[6];
    for(int e=0;e<6;e++) edge_pos[e] = (int)((long long)(e+1)*N/7) + 19*e;

    float nodes[7][64], *Kl2, *Vl2; GraphBrain gb;
    build_graph_1m(N, edge_pos, nodes, &Kl2, &Vl2, &gb);

    float q_xp[64], q_ph[64]; uint64_t r=31337ULL;
    for(int d=0;d<64;d++) q_xp[d] = 0.55f*nodes[0][d] + 0.85f*rand_normal(&r);
    float n2=0; for(int d=0;d<64;d++) n2+=q_xp[d]*q_xp[d];
    float sc=8.0f/sqrtf(n2); for(int d=0;d<64;d++){q_xp[d]*=sc; q_ph[d]=q_xp[d];}

    printf("=== 6-HOP HETERO-ASSOCIATIVE REASONER (N=%d, beta=%.1f) ===\n", N, beta);
    printf("Initial corrupted cue cos(Q0,Node0) = %.4f\n", cosine_sim(q_xp, nodes[0]));

    double tot_ms=0; int exact_edges=0;
    for(int hop=0; hop<6; hop++){
        float next_xp[64], next_ph[64]; int arg=0, ck=0;
        double t0=now_ms(); hop_xpv4(&gb, q_xp, beta, next_xp, &arg, &ck); double dt=now_ms()-t0; tot_ms+=dt;
        hop_photon(Kl2, Vl2, gb.M2, q_ph, beta, next_ph);
        if(hop < 5){
            float rn2=0;
            for(int d=0;d<64;d++){ next_xp[d] += 0.15f*rand_normal(&r); rn2+=next_xp[d]*next_xp[d]; }
            float rsc=8.0f/sqrtf(rn2); for(int d=0;d<64;d++) next_xp[d]*=rsc;
        }
        memcpy(q_xp, next_xp, 256); memcpy(q_ph, next_ph, 256);
        int edge_ok = (arg == edge_pos[hop]);
        exact_edges += edge_ok;
        printf("  Hop %d->%d: %.3fms | edge=%d/%d %s | ck=%5d/%d | cos(XPv4,Node%d)=%.5f | cos(PHOTON,Node%d)=%.4f\n",
               hop, hop+1, dt, arg, edge_pos[hop], edge_ok?"OK":"MISS", ck, gb.M2, hop+1, cosine_sim(q_xp, nodes[hop+1]), hop+1, cosine_sim(q_ph, nodes[hop+1]));
    }
    printf("TOTAL: %.3f ms | edges %d/6 | Final cos(XPv4, Node6) = %.5f\n", tot_ms, exact_edges, cosine_sim(q_xp, nodes[6]));

    free(Kl2); free(Vl2); free(gb.pages); free(gb.C_L_q); free(gb.C_U_q);
    free(gb.k_l2_i8); free(gb.v_l2_i8); free(gb.k_i8); free(gb.v_i8);
    free(gb.C_scale); free(gb.k_l2_sc); free(gb.v_l2_sc); free(gb.C_radius); free(gb.k_sc); free(gb.v_sc);
    return 0;
}
