/* nashcount.c -- exact count of all Nash equilibria of random n x n bimatrix games
 * with iid N(0,1) payoffs (nondegenerate with probability one).
 *
 * Method: enumerate every vertex of player 2's best-response polytope
 *     Q = { y >= 0 : (A + c) y <= 1 }      (c makes all entries >= 1)
 * by graph search over its 1-skeleton (Q is a simple polytope for generic A).
 * A nonzero vertex with binding rows I and support J (|I| = |J| = k) is exactly a
 * support pair where "player 2's half" of the equilibrium conditions holds:
 * y in the interior of Delta_J makes I exactly player 1's best-response set.
 * For each such vertex we test player 1's half directly from B:
 * x in the interior of Delta_I with B_IJ^T x = v 1 and x.B_{I,j} < v for j not in J.
 * Equilibria of a nondegenerate game correspond one-to-one to pairs passing both.
 *
 * Usage:
 *   nashcount rand n first_id count seed      -> one line per game
 *   nashcount file path                       -> games read from a text file
 *       (format: n, then A row-major, then B row-major, repeated)
 * Output per game:  n id N V nearties maxk kcounts(k=1..n)
 *   N = number of equilibria, V = number of nonzero vertices of Q,
 *   nearties = ratio-test or sign tests closer than 1e-9 (0 means clean).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>

#define MAXN 64
typedef uint64_t u64;
#ifndef REAL
#define REAL double
#endif
#ifdef LONGD
#define FABS fabsl
#else
#define FABS fabs
#endif

/* ---------- RNG: xoshiro256** seeded by splitmix64, Box-Muller normals ---------- */
static u64 s[4];
static u64 splitmix(u64 *x){ u64 z=(*x+=0x9e3779b97f4a7c15ULL); z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL; z=(z^(z>>27))*0x94d049bb133111ebULL; return z^(z>>31);}
static void seed_rng(u64 a){ u64 x=a; for(int i=0;i<4;i++) s[i]=splitmix(&x);}
static inline u64 rotl(u64 x,int k){return (x<<k)|(x>>(64-k));}
static u64 next64(void){ u64 r=rotl(s[1]*5,7)*9, t=s[1]<<17; s[2]^=s[0]; s[3]^=s[1]; s[1]^=s[2]; s[0]^=s[3]; s[2]^=t; s[3]=rotl(s[3],45); return r;}
static double unif(void){ return ((next64()>>11)+0.5)*(1.0/9007199254740992.0);}
static double gauss(void){ static int have=0; static double g2; if(have){have=0;return g2;}
  double u=unif(), v=unif(), r=sqrt(-2*log(u)); g2=r*sin(2*M_PI*v); have=1; return r*cos(2*M_PI*v);}

/* ---------- hash set of (I,J) masks ---------- */
typedef struct { u64 I, J; } key;
static key *tab=NULL; static u64 cap=0, used=0;
static inline u64 hk(u64 I,u64 J){ u64 h=I*0x9E3779B97F4A7C15ULL ^ (J+0x632BE59BD9B4E019ULL)*0xC2B2AE3D27D4EB4FULL; h^=h>>29; h*=0xBF58476D1CE4E5B9ULL; h^=h>>32; return h;}
/* empty slot marker: I = J = all ones (never a valid vertex since |I|=|J|<=n<64) */
static void tab_init(u64 c){ free(tab); cap=c; used=0; tab=malloc(cap*sizeof(key)); if(!tab){fprintf(stderr,"oom\n");exit(1);} memset(tab,0xff,cap*sizeof(key)); }
static int tab_insert(u64 I,u64 J);
static void tab_grow(void){ key *old=tab; u64 oc=cap; tab=NULL; tab_init(oc*2); for(u64 i=0;i<oc;i++) if(~old[i].I) tab_insert(old[i].I,old[i].J); free(old);}
static int tab_insert(u64 I,u64 J){ if(2*(used+1)>cap) tab_grow(); u64 m=cap-1, h=hk(I,J)&m;
  while(~tab[h].I){ if(tab[h].I==I && tab[h].J==J) return 0; h=(h+1)&m; }
  tab[h].I=I; tab[h].J=J; used++; return 1; }

/* ---------- stack ---------- */
static key *stk=NULL; static u64 scap=0, sp=0;
static void push(u64 I,u64 J){ if(sp==scap){ scap=scap?2*scap:1<<20; stk=realloc(stk,scap*sizeof(key)); if(!stk){fprintf(stderr,"oom\n");exit(1);} } stk[sp].I=I; stk[sp].J=J; sp++; }

/* ---------- linear algebra ---------- */
/* invert k x k matrix M (row-major, stride MAXN) into Inv; returns 0 if singular */
static int invert(int k, REAL M[][MAXN], REAL Inv[][MAXN]){
  static REAL W[MAXN][2*MAXN];
  for(int i=0;i<k;i++){ for(int j=0;j<k;j++){W[i][j]=M[i][j]; W[i][k+j]=(i==j);} }
  for(int c=0;c<k;c++){ int p=c; REAL best=FABS(W[c][c]);
    for(int r=c+1;r<k;r++) if(FABS(W[r][c])>best){best=FABS(W[r][c]);p=r;}
    if(best<1e-300) return 0;
    if(p!=c) for(int j=0;j<2*k;j++){REAL t=W[c][j];W[c][j]=W[p][j];W[p][j]=t;}
    REAL iv=1.0/W[c][c]; for(int j=0;j<2*k;j++) W[c][j]*=iv;
    for(int r=0;r<k;r++) if(r!=c){ REAL f=W[r][c]; if(f!=0) for(int j=c;j<2*k;j++) W[r][j]-=f*W[c][j]; } }
  for(int i=0;i<k;i++) for(int j=0;j<k;j++) Inv[i][j]=W[i][k+j];
  return 1; }
/* solve k x k system M z = rhs by Gaussian elimination with partial pivoting */
static int solve(int k, REAL M[][MAXN], REAL *rhs, REAL *z){
  static REAL W[MAXN][MAXN+1];
  for(int i=0;i<k;i++){ for(int j=0;j<k;j++) W[i][j]=M[i][j]; W[i][k]=rhs[i]; }
  for(int c=0;c<k;c++){ int p=c; REAL best=FABS(W[c][c]);
    for(int r=c+1;r<k;r++) if(FABS(W[r][c])>best){best=FABS(W[r][c]);p=r;}
    if(best<1e-300) return 0;
    if(p!=c) for(int j=c;j<=k;j++){REAL t=W[c][j];W[c][j]=W[p][j];W[p][j]=t;}
    for(int r=c+1;r<k;r++){ REAL f=W[r][c]/W[c][c]; if(f!=0) for(int j=c;j<=k;j++) W[r][j]-=f*W[c][j]; } }
  for(int i=k-1;i>=0;i--){ REAL t=W[i][k]; for(int j=i+1;j<k;j++) t-=W[i][j]*z[j]; z[i]=t/W[i][i]; }
  return 1; }

/* ---------- the game ---------- */
static int n;
static double A[MAXN][MAXN], B[MAXN][MAXN];
static REAL Ap[MAXN][MAXN], AJ[MAXN][MAXN];
static long nearties;
static const double TIE=1e-9;

/* player 1's half: support I for x, best-response set J for player 2 */
static int check_B(int k,const int *Ii,const int *Jj,u64 Jmask){
  static REAL M[MAXN][MAXN]; REAL one[MAXN], w[MAXN];
  for(int a=0;a<k;a++) for(int b=0;b<k;b++) M[a][b]=B[Ii[b]][Jj[a]];   /* row a: column Jj[a] of B, over I */
  for(int a=0;a<k;a++) one[a]=1.0;
  if(!solve(k,M,one,w)) { nearties++; return 0; }
  REAL sw=0; for(int a=0;a<k;a++) sw+=w[a];
  REAL x[MAXN]; for(int a=0;a<k;a++){ x[a]=w[a]/sw; }
  for(int a=0;a<k;a++){ if(FABS(x[a])<TIE) nearties++; if(x[a]<=0) return 0; }
  REAL v=1.0/sw;
  for(int j=0;j<n;j++) if(!((Jmask>>j)&1)){ REAL t=0; for(int a=0;a<k;a++) t+=x[a]*B[Ii[a]][j];
      if(FABS(t-v)<TIE*(1+FABS(v))) nearties++; if(t>=v) return 0; }
  return 1; }

static long kcount[MAXN+1];

/* process one vertex: generate neighbours, test equilibrium. returns 1 if equilibrium */
static int process(u64 I,u64 J){
  int Ii[MAXN],Jj[MAXN],O[MAXN],Jc[MAXN],k=0,kc=0,no=0;
  for(int i=0;i<n;i++){ if((I>>i)&1) Ii[k++]=i; else O[no++]=i; }
  for(int j=0,t=0;j<n;j++){ if((J>>j)&1) Jj[t++]=j; else Jc[kc++]=j; }
  if(k==0){ /* origin */
    for(int j=0;j<n;j++){ int b=0; for(int i=1;i<n;i++) if(Ap[i][j]>Ap[b][j]) b=i;
      if(tab_insert(1ULL<<b,1ULL<<j)) push(1ULL<<b,1ULL<<j); }
    return 0; }
  static REAL M[MAXN][MAXN], Mi[MAXN][MAXN], R[MAXN][MAXN];
  REAL y[MAXN], sl[MAXN], d[MAXN], r[MAXN];
  for(int i=0;i<n;i++) for(int b=0;b<k;b++) AJ[i][b]=Ap[i][Jj[b]];
  for(int a=0;a<k;a++) for(int b=0;b<k;b++) M[a][b]=AJ[Ii[a]][b];
  if(!invert(k,M,Mi)){ nearties++; return 0; }
  for(int a=0;a<k;a++){ REAL t=0; for(int b=0;b<k;b++) t+=Mi[a][b]; y[a]=t; if(t<TIE) nearties++; }
  for(int o=0;o<no;o++){ REAL t=0; for(int b=0;b<k;b++) t+=AJ[O[o]][b]*y[b]; sl[o]=1.0-t; if(sl[o]<TIE) nearties++; }
  for(int o=0;o<no;o++) for(int a=0;a<k;a++){ REAL t=0; for(int b=0;b<k;b++) t+=AJ[O[o]][b]*Mi[b][a]; R[o][a]=t; }
  /* drops: m<k drops row Ii[m]; m>=k drops zero label Jc[m-k] */
  for(int m=0;m<k+kc;m++){
    int jent=-1;
    if(m<k){ for(int b=0;b<k;b++) d[b]=-Mi[b][m]; for(int o=0;o<no;o++) r[o]=-R[o][m]; }
    else { jent=Jc[m-k]; REAL col[MAXN]; for(int a=0;a<k;a++) col[a]=Ap[Ii[a]][jent];
      for(int b=0;b<k;b++){ REAL t=0; for(int a=0;a<k;a++) t+=Mi[b][a]*col[a]; d[b]=-t; }
      for(int o=0;o<no;o++){ REAL t=Ap[O[o]][jent]; for(int a=0;a<k;a++) t-=R[o][a]*col[a]; r[o]=t; } }
    REAL best=INFINITY, second=INFINITY; int bt=-1, bi=-1; /* bt 0: J coordinate bi hits zero; 1: row O[bi] binds */
    for(int b=0;b<k;b++) if(d[b]<0){ REAL t=y[b]/(-d[b]); if(t<best){second=best;best=t;bt=0;bi=b;} else if(t<second) second=t; }
    for(int o=0;o<no;o++) if(r[o]>0){ REAL t=sl[o]/r[o]; if(t<best){second=best;best=t;bt=1;bi=o;} else if(t<second) second=t; }
    if(bt<0){ fprintf(stderr,"unbounded edge?\n"); nearties++; continue; }
    if(second-best < TIE*(1+best)) nearties++;
    u64 I2=I, J2=J;
    if(m<k) I2&=~(1ULL<<Ii[m]); else J2|=(1ULL<<jent);
    if(bt==0) J2&=~(1ULL<<Jj[bi]); else I2|=(1ULL<<O[bi]);
    if(tab_insert(I2,J2)) push(I2,J2);
  }
  if(check_B(k,Ii,Jj,J)){ kcount[k]++; return 1; }
  return 0; }

static void count_game(long id){
  double mn=INFINITY; for(int i=0;i<n;i++) for(int j=0;j<n;j++) if(A[i][j]<mn) mn=A[i][j];
  for(int i=0;i<n;i++) for(int j=0;j<n;j++) Ap[i][j]=A[i][j]-mn+1.0;
  memset(kcount,0,sizeof kcount); nearties=0;
  u64 c=1<<16; tab_init(c); sp=0;
  tab_insert(0,0); push(0,0);
  long N=0;
  while(sp){ sp--; key v=stk[sp]; N+=process(v.I,v.J); }
  int maxk=0; for(int k=1;k<=n;k++) if(kcount[k]) maxk=k;
  printf("%d %ld %ld %llu %ld %d", n, id, N, (unsigned long long)(used-1), nearties, maxk);
  for(int k=1;k<=n;k++) printf(" %ld",kcount[k]); printf("\n"); fflush(stdout);
}

int main(int argc,char**argv){
  if(argc>=6 && !strcmp(argv[1],"rand")){
    n=atoi(argv[2]); long first=atol(argv[3]), cnt=atol(argv[4]); u64 seed=strtoull(argv[5],0,10);
    if(n<1||n>=MAXN){fprintf(stderr,"n out of range\n");return 1;}
    for(long id=first; id<first+cnt; id++){
      seed_rng(seed*1000003ULL ^ ((u64)n<<40) ^ (u64)id);
      for(int i=0;i<n;i++) for(int j=0;j<n;j++) A[i][j]=gauss();
      for(int i=0;i<n;i++) for(int j=0;j<n;j++) B[i][j]=gauss();
      count_game(id); }
    return 0; }
  if(argc>=6 && !strcmp(argv[1],"sums")){ /* same games as 'rand': print row sums of A and column sums of B */
    n=atoi(argv[2]); long first=atol(argv[3]), cnt=atol(argv[4]); u64 seed=strtoull(argv[5],0,10);
    for(long id=first; id<first+cnt; id++){
      seed_rng(seed*1000003ULL ^ ((u64)n<<40) ^ (u64)id);
      for(int i=0;i<n;i++) for(int j=0;j<n;j++) A[i][j]=gauss();
      for(int i=0;i<n;i++) for(int j=0;j<n;j++) B[i][j]=gauss();
      printf("%d %ld",n,id);
      for(int i=0;i<n;i++){ double t=0; for(int j=0;j<n;j++) t+=A[i][j]; printf(" %.6f",t); }
      for(int j=0;j<n;j++){ double t=0; for(int i=0;i<n;i++) t+=B[i][j]; printf(" %.6f",t); }
      printf("\n"); }
    return 0; }
  if(argc>=3 && !strcmp(argv[1],"file")){
    FILE*f=fopen(argv[2],"r"); if(!f){perror("open");return 1;} long id=0;
    while(fscanf(f,"%d",&n)==1){
      for(int i=0;i<n;i++) for(int j=0;j<n;j++) if(fscanf(f,"%lf",&A[i][j])!=1) return 1;
      for(int i=0;i<n;i++) for(int j=0;j<n;j++) if(fscanf(f,"%lf",&B[i][j])!=1) return 1;
      count_game(id++); }
    return 0; }
  fprintf(stderr,"usage: nashcount rand n first count seed | nashcount file path\n"); return 1; }
