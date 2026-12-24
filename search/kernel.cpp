// clang++ -O3 -std=c++20 -march=native -DACCELERATE_NEW_LAPACK -shared -fPIC kernel.cpp -framework Accelerate -o kernel.dylib
// K = sum over pieces of factor * W^T (1 x Z) W for every block; squared negative part of K - s, its derivative with respect to Z, lowest eigenvalues.
// evaluate_f works in single precision (optimizer), evaluate_d in double precision (final tests).
#include <Accelerate/Accelerate.h>
#include <vector>
#include <thread>
#include <atomic>
#include <mutex>
#include <algorithm>
#include <cmath>
#include <random>
#include <cstring>
using namespace std; typedef long long ll; typedef __LAPACK_int li;
static int potrf(ll n,float*K){ li N=n,i; spotrf_("L",&N,K,&N,&i); return i; } static int potrf(ll n,double*K){ li N=n,i; dpotrf_("L",&N,K,&N,&i); return i; }
static void trsm(CBLAS_TRANSPOSE t,ll n,ll m,const float*K,float*x){ cblas_strsm(CblasColMajor,CblasLeft,CblasLower,t,CblasNonUnit,n,m,1.f,K,n,x,n); } static void trsm(CBLAS_TRANSPOSE t,ll n,ll m,const double*K,double*x){ cblas_dtrsm(CblasColMajor,CblasLeft,CblasLower,t,CblasNonUnit,n,m,1.,K,n,x,n); }
static void gemm(CBLAS_TRANSPOSE t,ll a,ll b,ll c,float al,const float*x,ll lx,const float*y,ll ly,float be,float*z,ll lz){ cblas_sgemm(CblasColMajor,t,CblasNoTrans,a,b,c,al,x,lx,y,ly,be,z,lz); } static void gemm(CBLAS_TRANSPOSE t,ll a,ll b,ll c,double al,const double*x,ll lx,const double*y,ll ly,double be,double*z,ll lz){ cblas_dgemm(CblasColMajor,t,CblasNoTrans,a,b,c,al,x,lx,y,ly,be,z,lz); }
static void geqrf(li n,li b,float*x,float*t,float*w,li l){ li i; sgeqrf_(&n,&b,x,&n,t,w,&l,&i); } static void geqrf(li n,li b,double*x,double*t,double*w,li l){ li i; dgeqrf_(&n,&b,x,&n,t,w,&l,&i); }
static void orgqr(li n,li b,float*x,float*t,float*w,li l){ li i; sorgqr_(&n,&b,&b,x,&n,t,w,&l,&i); } static void orgqr(li n,li b,double*x,double*t,double*w,li l){ li i; dorgqr_(&n,&b,&b,x,&n,t,w,&l,&i); }
static void mtrans(const float*x,float*y,ll a,ll b){ vDSP_mtrans(x,1,y,1,a,b); } static void mtrans(const double*x,double*y,ll a,ll b){ vDSP_mtransD(x,1,y,1,a,b); }
template<class R> struct Data { const ll *bn,*bp; const double *pf; const ll *pz,*pm,*pr,*pi,*ip; const int *ix; const R *vx; };
template<class R> struct Work { vector<R> K,D,Dt,Kt,V,h,tau,wk,B; vector<double> dg; vector<int> pos,s; };
template<class R> static void assemble(const Data<R>&d,ll b,const R*Z,Work<R>&w){
  ll n=d.bn[b]; w.K.assign(n*n,0); w.pos.assign(n,-1); R*K=w.K.data();
  for(ll p=d.bp[b];p<d.bp[b+1];p++){ ll m=d.pm[p]; const R*z=Z+d.pz[p]; R f=d.pf[p];
    for(ll r=0;r<d.pr[p];r++){ const ll*q=d.ip+d.pi[p]+r*m; w.s.clear();
      for(ll e=q[0];e<q[m];e++){ int c=d.ix[e]; if(w.pos[c]<0){ w.pos[c]=0; w.s.push_back(c);} }
      if(w.s.empty()) continue;
      sort(w.s.begin(),w.s.end()); ll k=w.s.size(); for(ll i=0;i<k;i++) w.pos[w.s[i]]=i;
      w.Dt.assign(k*m,0); w.D.resize(k*m); w.Kt.assign(k*k,0);
      for(ll j=0;j<m;j++) for(ll e=q[j];e<q[j+1];e++){ R v=f*d.vx[e]; R*__restrict x=&w.Dt[w.pos[d.ix[e]]*m]; const R*__restrict y=z+j*m; for(ll i=0;i<m;i++) x[i]+=v*y[i]; }
      mtrans(w.Dt.data(),w.D.data(),m,k);
      for(ll j=0;j<m;j++) for(ll e=q[j];e<q[j+1];e++){ R v=d.vx[e]; ll a=w.pos[d.ix[e]]; R*__restrict x=&w.Kt[a*k]; const R*__restrict y=&w.D[j*k]; for(ll i=0;i<=a;i++) x[i]+=v*y[i]; }
      for(ll a=0;a<k;a++){ R*x=K+(ll)w.s[a]*n; const R*y=&w.Kt[a*k]; for(ll i=0;i<=a;i++) x[w.s[i]]+=y[i]; w.pos[w.s[a]]=-1; }
    } }
  const ll B=64; for(ll a=0;a<n;a+=B) for(ll c=0;c<=a;c+=B) for(ll i=a;i<min(n,a+B);i++) for(ll j=c;j<min(i,c+B);j++) K[j*n+i]=K[i*n+j];
  w.dg.resize(n); for(ll i=0;i<n;i++) w.dg[i]=K[i*n+i];
}
template<class R> static bool factor(Work<R>&w,ll n,double s){ R*K=w.K.data(); for(ll i=0;i<n;i++) K[i*n+i]=w.dg[i]-s; return potrf(n,K)==0; } // uses the triangle i<=j in row order; the other one keeps K
template<class R> static void restore(Work<R>&w,ll n){ R*K=w.K.data(); const ll B=64; for(ll a=0;a<n;a+=B) for(ll b=0;b<=a;b+=B) for(ll i=a;i<min(n,a+B);i++) for(ll j=b;j<min(i,b+B);j++) K[j*n+i]=K[i*n+j]; }
// eigenpairs of K below s: small blocks directly, large ones by block Lanczos with the inverse of K - s + dl. Values minus s, vectors as columns.
template<class R> static void negative(Work<R>&w,ll n,double s,double last,ll want,vector<double>&val,vector<R>&vec,bool clean){
  R*K=w.K.data(); val.clear(); vec.clear(); if(!clean) restore(w,n);
  if(n<=300){ vector<double> A(n*n); for(ll i=0;i<n*n;i++) A[i]=K[i]; for(ll i=0;i<n;i++) A[i*n+i]=w.dg[i]-s; li N=n,M,info,iu=0,lw=-1,liw=-1; double vl=-1e9,vu=0,ab=0,q; li qi; vector<double> W(n),Zv(n*n); vector<li> sup(2*n);
    dsyevr_("V","V","L",&N,A.data(),&N,&vl,&vu,&iu,&iu,&ab,&M,W.data(),Zv.data(),&N,sup.data(),&q,&lw,&qi,&liw,&info); lw=(li)q; liw=qi; vector<double> wk(lw); vector<li> iw(liw);
    dsyevr_("V","V","L",&N,A.data(),&N,&vl,&vu,&iu,&iu,&ab,&M,W.data(),Zv.data(),&N,sup.data(),wk.data(),&lw,iw.data(),&liw,&info); val.assign(W.begin(),W.begin()+M); vec.assign(Zv.begin(),Zv.begin()+M*n); return; }
  double dl=last<0?max(-1.3*last,sizeof(R)==4?3e-5:1e-8):1e-4; while(!factor(w,n,s-dl)){ dl*=3; restore(w,n); }
  ll bs=max<ll>(8,min<ll>(48,want/4)),mx=min<ll>(n,max<ll>(1500,6*bs)); vector<R>&V=w.V; V.resize((mx+bs)*n); vector<double> H(mx*mx,0.),Bj(bs*bs); w.h.resize((mx+bs)*bs); w.tau.resize(bs); w.wk.resize(bs*64); mt19937_64 g(n); normal_distribution<double> nd; for(ll i=0;i<n*bs;i++) V[i]=nd(g);
  auto qr=[&](R*x,bool keep){ geqrf(n,bs,x,w.tau.data(),w.wk.data(),bs*64); if(keep) for(ll j=0;j<bs;j++) for(ll i=0;i<bs;i++) Bj[j*bs+i]=i<=j?x[j*n+i]:0.; orgqr(n,bs,x,w.tau.data(),w.wk.data(),bs*64); };
  qr(V.data(),false);
  for(ll m=0;;){ R*x=&V[(m+bs)*n]; memcpy(x,&V[m*n],n*bs*sizeof(R)); trsm(CblasNoTrans,n,bs,K,x); trsm(CblasTrans,n,bs,K,x); m+=bs;
    for(int t=0;t<2;t++){ gemm(CblasTrans,m,bs,n,1,V.data(),n,x,n,0,w.h.data(),m); gemm(CblasNoTrans,n,bs,m,-1,V.data(),n,w.h.data(),m,1,x,n); for(ll j=0;j<bs;j++) for(ll i=0;i<m;i++) H[(m-bs+j)*mx+i]+=w.h[j*m+i]; }
    bool full=m+bs>mx; qr(x,true);
    if(m>=want+2*bs||full){ vector<double> Q(m*m),D(m),wq(m*34); for(ll j=0;j<m;j++) for(ll i=0;i<=j;i++) Q[j*m+i]=H[j*mx+i]; li M=m,lw=m*34,info; dsyev_("V","U",&M,Q.data(),&M,D.data(),wq.data(),&lw,&info);
      bool seen=false; double bad=0; ll c=0; for(ll i=m-1;i>=0;i--){ double r=0; for(ll p=0;p<bs;p++){ double z=0; for(ll j=p;j<bs;j++) z+=Bj[j*bs+p]*Q[i*m+m-bs+j]; r+=z*z; } r=sqrt(r)/fabs(D[i]); if(D[i]<=0||1/D[i]-dl>=0){ seen=r<.3; break; } c++; bad=max(bad,r*min(1.,(dl-1/D[i])/dl)); }
      if((seen&&bad<(sizeof(R)==4?3e-4:3e-5))||full){ val.resize(c); vec.assign(c*n,0); for(ll i=0;i<c;i++) val[i]=1/D[m-1-i]-dl; if(c){ vector<R> Y(c*m); for(ll i=0;i<c;i++) for(ll j=0;j<m;j++) Y[i*m+j]=Q[(m-1-i)*m+j]; gemm(CblasNoTrans,n,c,m,1,V.data(),n,Y.data(),m,0,vec.data(),n); } return; } want=m+bs; } }
}
// mode 0: only test K >= s (low = 1 if true, -1 if not); mode 1: value, trace, derivative; mode 2: lowest eigenvalue minus s in low
template<class R> static void evaluate(Data<R> d,const ll*act,ll na,const R*Z,ll nz,double s,int mode,int nt,double*low,ll*neg,double*out,double*G){
  atomic<ll> next(0); mutex mu; out[0]=out[1]=0; vector<ll> o(act,act+na); const ll*bn=d.bn; sort(o.begin(),o.end(),[&](ll a,ll b){return bn[a]>bn[b];});
  auto run=[&]{ Work<R> w; vector<double> g(mode==1?nz:0),val,x; vector<R> vec; double v=0,tr=0; for(;;){ ll q=next++; if(q>=na) break; ll b=o[q],n=bn[b]; assemble(d,b,Z,w);
      if(mode==2){ double sh=s,step=1e-3; while(!factor(w,n,sh)){ sh-=step; step*=2; restore(w,n);} vector<R> y(n); vector<double> t(n),y2(n); mt19937_64 e(b); normal_distribution<double> nd; for(auto&u:y) u=nd(e); double la=0; for(int k=0;k<600;k++){ double r=0; for(ll i=0;i<n;i++) r+=(double)y[i]*y[i]; r=sqrt(r); for(ll i=0;i<n;i++) t[i]=y[i]=y[i]/r; trsm(CblasNoTrans,n,1,w.K.data(),y.data()); trsm(CblasTrans,n,1,w.K.data(),y.data()); double nw=0; for(ll i=0;i<n;i++) nw+=t[i]*y[i]; nw=1/nw; if(k>5&&fabs(nw-la)<1e-10){la=nw;break;} la=nw; } low[b]=la+sh-s; continue; }
      bool known=mode==1&&n>300&&neg[b]>0; if(!known&&factor(w,n,s)){ low[b]=1; if(mode) neg[b]=0; continue; } if(mode==0){ low[b]=-1; continue; }
      negative(w,n,s,low[b],neg[b]+neg[b]/2,val,vec,known); ll k=val.size(); neg[b]=k; if(k==0){ low[b]=1; continue; } low[b]=*min_element(val.begin(),val.end());
      vector<double> U(k*n); for(ll i=0;i<k;i++){ v+=val[i]*val[i]; tr-=val[i]; double a=sqrt(-val[i]); for(ll j=0;j<n;j++) U[j*k+i]=a*vec[i*n+j]; }
      for(ll p=d.bp[b];p<d.bp[b+1];p++){ ll m=d.pm[p]; x.assign(m*d.pr[p]*k,0.);
        for(ll r=0;r<d.pr[p];r++) for(ll j=0;j<m;j++){ double*y=&x[(j*d.pr[p]+r)*k]; const ll*c=d.ip+d.pi[p]+r*m+j; for(ll e=c[0];e<c[1];e++){ double a=d.vx[e]; const double*u=&U[(ll)d.ix[e]*k]; for(ll i=0;i<k;i++) y[i]+=a*u[i]; } }
        cblas_dsyrk(CblasRowMajor,CblasLower,CblasNoTrans,m,d.pr[p]*k,-2*d.pf[p],x.data(),d.pr[p]*k,1.,&g[d.pz[p]],m); } }
    lock_guard<mutex> l(mu); out[0]+=v; out[1]+=tr; if(mode==1) for(ll i=0;i<nz;i++) G[i]+=g[i]; };
  vector<thread> T; for(int i=0;i<nt;i++) T.emplace_back(run); for(auto&t:T) t.join(); }
#define EXPORT(name,R) void name(const ll*bn,const ll*bp,const double*pf,const ll*pz,const ll*pm,const ll*pr,const ll*pi,const ll*ip,const int*ix,const R*vx,const ll*act,ll na,const R*Z,ll nz,double s,int mode,int nt,double*low,ll*neg,double*out,double*G){ evaluate<R>(Data<R>{bn,bp,pf,pz,pm,pr,pi,ip,ix,vx},act,na,Z,nz,s,mode,nt,low,neg,out,G); }
extern "C" { EXPORT(evaluate_f,float) EXPORT(evaluate_d,double) }
