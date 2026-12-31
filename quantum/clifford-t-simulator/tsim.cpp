// tsim: a small Clifford+T simulator, to ask one question:
// how much more work does one extra T gate cost?
//
// Three ways to simulate the same circuit:
//   1. full state vector         exact, memory 2^n, used here as the reference
//   2. split every T gate        exact, 2^t Clifford circuits
//   3. sample the split          approximate, about 1.17^t / d^2 Clifford circuits for error d
//
// The trick behind 2 and 3:  T = a*I + b*S,  so a circuit with t T gates is a
// weighted sum of circuits that have no T gate. Clifford circuits are cheap.
// They are stored in "CH form" (Bravyi, Browne, Calpin, Campbell, Gosset, Howard, 2019).
//
// build:  g++ -O2 -std=c++17 tsim.cpp -o tsim
// use:    ./tsim check          compare all methods with the state vector
//         ./tsim cost           measure the cost of each extra T gate
//         ./tsim run FILE BITS  amplitude of BITS, for a circuit in FILE

#include <bits/stdc++.h>
using namespace std;

typedef unsigned long long ull;
typedef complex<double> cd;

const cd I1(0,1);
const double PI=acos(-1.0);

mt19937_64 rng(7);

int par(ull x)
{
    return __builtin_popcountll(x)&1;
}

cd ip(int k)
{
    k=((k%4)+4)%4;
    if(k==0) return 1;
    if(k==1) return I1;
    if(k==2) return -1;
    return -I1;
}

// one gate: H a, S a, T a, C a b (control a, target b), Z a b (controlled Z)
struct Gate
{
    char g;
    int a,b;
};

// ---------- method 1: full state vector ----------
struct Vec
{
    int n;
    vector<cd> v;
    Vec(int n):n(n),v(1ull<<n)
    {
        v[0]=1;
    }
    void add(const Gate &g)
    {
        ull A=1ull<<g.a,B=(g.g=='C'||g.g=='Z')?1ull<<g.b:0;
        cd w=polar(1.0,PI/4);
        double r=sqrt(0.5);
        for(ull i=0;i<v.size();i++)
        {
            if(g.g=='H'&&!(i&A))
            {
                cd x=v[i],y=v[i|A];
                v[i]=(x+y)*r;
                v[i|A]=(x-y)*r;
            }
            if(g.g=='S'&&(i&A)) v[i]*=I1;
            if(g.g=='T'&&(i&A)) v[i]*=w;
            if(g.g=='Z'&&(i&A)&&(i&B)) v[i]=-v[i];
            if(g.g=='C'&&(i&A)&&!(i&B)) swap(v[i],v[i|B]);
        }
    }
};

// ---------- a Clifford state in CH form ----------
// state = w * Uc * Uh * |s>,  Uh = H on the qubits in v,  Uc = only C, Z and S gates
// F, G, M, y say what Uc does to X and Z on each qubit. Each row is one 64-bit word.
struct Ch
{
    int n;
    vector<ull> F,G,M;
    vector<int> y;
    ull v,s;
    cd w;

    Ch(int n):n(n),F(n),G(n),M(n),y(n),v(0),s(0),w(1)
    {
        for(int i=0;i<n;i++)
        {
            F[i]=G[i]=1ull<<i;
        }
    }

    // gate placed after Uc
    void S(int q)
    {
        M[q]^=G[q];
        y[q]=(y[q]+3)%4;
    }
    void Z(int q,int r)
    {
        M[q]^=G[r];
        M[r]^=G[q];
    }
    void C(int q,int r)
    {
        y[q]=(y[q]+y[r]+2*par(M[q]&F[r]))%4;
        G[r]^=G[q];
        F[q]^=F[r];
        M[q]^=M[r];
    }

    // gate placed before Uc
    void Sr(int q)
    {
        for(int i=0;i<n;i++)
        {
            ull f=(F[i]>>q)&1;
            M[i]^=f<<q;
            y[i]=(y[i]+3*(int)f)%4;
        }
    }
    void Zr(int q,int r)
    {
        for(int i=0;i<n;i++)
        {
            ull f=(F[i]>>q)&1,g=(F[i]>>r)&1;
            M[i]^=g<<q;
            M[i]^=f<<r;
            y[i]=(y[i]+2*(int)(f&g))%4;
        }
    }
    void Cr(int q,int r)
    {
        for(int i=0;i<n;i++)
        {
            G[i]^=((G[i]>>r)&1)<<q;
            F[i]^=((F[i]>>q)&1)<<r;
            M[i]^=((M[i]>>r)&1)<<q;
        }
    }

    // H = (X+Z)/sqrt(2), so H turns |s> into a sum of two basis states t and u
    void H(int p)
    {
        ull t=s^(G[p]&v);
        ull u=s^(F[p]&~v)^(M[p]&v);
        int a=par(G[p]&~v&s);
        int b=par(M[p]&~v&s)^par(F[p]&v&(M[p]^s));
        int d=(y[p]+2*(a+b))%4;
        if(a) w=-w;
        join(t,u,d);
    }

    // rewrite Uh(|t> + i^d |u>)/sqrt(2) as a single CH form again
    void join(ull t,ull u,int d)
    {
        if(t==u)
        {
            w*=(1.0+ip(d))*sqrt(0.5);
            s=t;
            return;
        }
        ull x=t^u,A=x&~v,B=x&v;
        int q;
        if(A)
        {
            q=__builtin_ctzll(A);
            for(int i=0;i<n;i++)
            {
                if(i!=q&&((A>>i)&1)) Cr(q,i);
            }
            for(int i=0;i<n;i++)
            {
                if((B>>i)&1) Zr(q,i);
            }
        }
        else
        {
            q=__builtin_ctzll(B);
            for(int i=0;i<n;i++)
            {
                if(i!=q&&((B>>i)&1)) Cr(i,q);
            }
        }
        // now the two states differ only on qubit q
        ull e=1ull<<q;
        ull z=(t&e)?u:t;
        if(t&e)
        {
            w*=ip(d);
            d=(4-d)%4;
        }
        // one-qubit state H^v(|0> + i^d|1>)/sqrt(2) = c * S^a H^b |k>
        double r=sqrt(0.5);
        cd p0=r,p1=r*ip(d);
        if(v&e)
        {
            cd m0=(p0+p1)*r,m1=(p0-p1)*r;
            p0=m0;
            p1=m1;
        }
        for(int m=0;m<8;m++)
        {
            int a=m&1,b=(m>>1)&1,k=(m>>2)&1;
            cd q0=b?cd(r):cd(k==0),q1=b?cd(k?-r:r):cd(k==1);
            if(a) q1*=I1;
            cd c=conj(q0)*p0+conj(q1)*p1;
            if(abs(abs(c)-1)<1e-9)
            {
                w*=c;
                s=k?(z|e):(z&~e);
                v=b?(v|e):(v&~e);
                if(a) Sr(q);
                return;
            }
        }
        assert(false);
    }

    // amplitude <x|state>
    cd amp(ull x) const
    {
        ull f=0,m=0;
        int k=0;
        for(int i=0;i<n;i++)
        {
            if((x>>i)&1)
            {
                k+=y[i]+2*par(m&F[i]);
                f^=F[i];
                m^=M[i];
            }
        }
        k+=2*par(f&m);
        if((f^s)&~v) return 0;
        k+=2*par(f&s&v);
        return w*ip(k)*pow(2.0,-0.5*__builtin_popcountll(v));
    }

    void add(const Gate &g)
    {
        if(g.g=='H') H(g.a);
        if(g.g=='S') S(g.a);
        if(g.g=='C') C(g.a,g.b);
        if(g.g=='Z') Z(g.a,g.b);
    }
};

// T = ca*I + cb*S
const cd cb=(polar(1.0,PI/4)-1.0)/(I1-1.0);
const cd ca=1.0-cb;
const double L=abs(ca)+abs(cb); // L*L = 1.1716, the price of one T gate

// ---------- method 2: split every T gate, 2^t branches ----------
cd split(Ch c,const vector<Gate> &v,size_t i,ull x)
{
    for(;i<v.size();i++)
    {
        if(v[i].g=='T')
        {
            Ch d=c;
            d.S(v[i].a);
            return ca*split(c,v,i+1,x)+cb*split(d,v,i+1,x);
        }
        c.add(v[i]);
    }
    return c.amp(x);
}

// ---------- method 3: pick I or S at random for every T gate ----------
Ch pick(int n,const vector<Gate> &v)
{
    Ch c(n);
    for(const Gate &g:v)
    {
        if(g.g!='T')
        {
            c.add(g);
            continue;
        }
        if(rng()&1) // |ca| = |cb|, so a fair coin is the right choice
        {
            c.S(g.a);
            c.w*=cb/abs(cb)*L;
        }
        else
        {
            c.w*=ca/abs(ca)*L;
        }
    }
    return c;
}

// random circuit: t T gates with random Clifford gates around them
vector<Gate> rnd(int n,int t,int c,int st=-1)
{
    vector<Gate> v;
    auto cl=[&](int k)
    {
        for(int i=0;i<k;i++)
        {
            int g=rng()%4,a=rng()%n,b=rng()%n;
            while(n>1&&b==a)
            {
                b=rng()%n;
            }
            if(n==1) g%=2;
            v.push_back({"HSCZ"[g],a,b});
        }
    };
    cl(st<0?4*n:st);
    for(int i=0;i<t;i++)
    {
        v.push_back({'T',(int)(rng()%n),0});
        cl(c);
    }
    return v;
}

double now()
{
    return chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count();
}

// worst error of the CH form over random Clifford circuits that use only the gates in ok
double cliff(string ok,int R)
{
    double e=0;
    for(int i=0;i<R;i++)
    {
        int n=1+rng()%7;
        Vec a(n);
        Ch b(n);
        for(auto &g:rnd(n,0,0,8*n))
        {
            if(ok.find(g.g)==string::npos) continue;
            a.add(g);
            b.add(g);
        }
        for(ull x=0;x<(1ull<<n);x++)
        {
            e=max(e,abs(a.v[x]-b.amp(x)));
        }
    }
    return e;
}

int say(int k,string s,bool ok,double e)
{
    printf("checkpoint %d  %-44s %s  (%.2g)\n",k,s.c_str(),ok?"ok":"NOT YET",e);
    return ok?0:1;
}

int check()
{
    int bad=0;
    double e=max(abs(ca+cb-1.0),abs(ca+I1*cb-polar(1.0,PI/4)));
    bad+=say(1,"T = ca*I + cb*S, error",e<1e-12,e);
    e=cliff("HSZ",1000);
    bad+=say(2,"H, S, Z circuits, worst amplitude error",e<1e-9,e);
    e=cliff("HSZC",2000);
    bad+=say(3,"all Clifford circuits, worst amplitude error",e<1e-9,e);

    e=0;
    for(int i=0;i<320;i++) // small circuits, then 20 larger ones
    {
        int n=i<300?1+rng()%6:14,t=i<300?rng()%9:6;
        vector<Gate> v=rnd(n,t,8);
        Vec a(n);
        for(auto &g:v)
        {
            a.add(g);
        }
        for(int j=0;j<(i<300?1:20);j++)
        {
            ull x=rng()%(1ull<<n);
            e=max(e,abs(a.v[x]-split(Ch(n),v,0,x)));
        }
    }
    bad+=say(4,"split every T gate, worst amplitude error",e<1e-9,e);

    e=0;
    for(int r=0;r<20;r++) // 255 samples should give an error close to 0.1 for 8 T gates
    {
        int n=6,k=255;
        vector<Gate> v=rnd(n,8,10);
        Vec a(n);
        for(auto &g:v)
        {
            a.add(g);
        }
        vector<cd> q(1ull<<n);
        for(int i=0;i<k;i++)
        {
            Ch c=pick(n,v);
            for(ull x=0;x<q.size();x++)
            {
                q[x]+=c.amp(x)/(double)k;
            }
        }
        for(ull x=0;x<q.size();x++)
        {
            e+=norm(q[x]-a.v[x])/20;
        }
    }
    e=sqrt(e);
    bad+=say(5,"255 samples for 8 T gates, error near 0.1",e>0.07&&e<0.14,e);
    cout<<(bad?"not finished yet":"all correct")<<endl;
    return bad>0;
}

void cost()
{
    int n=8,R=8;
    double d=0.1;
    cout<<"A. does the predicted number of samples really give error "<<d<<"?  ("<<n<<" qubits, "<<R<<" random circuits)"<<endl;
    cout<<"   T gates   samples used   error we got   samples needed"<<endl;
    vector<double> X,Y;
    for(int t=4;t<=40;t+=4)
    {
        int k=(int)((pow(L,2*t)-1)/(d*d))+1;
        double e=0;
        for(int r=0;r<R;r++)
        {
            vector<Gate> v=rnd(n,t,10);
            Vec a(n);
            for(auto &g:v)
            {
                a.add(g);
            }
            vector<cd> q(1ull<<n);
            for(int i=0;i<k;i++)
            {
                Ch c=pick(n,v);
                for(ull x=0;x<q.size();x++)
                {
                    q[x]+=c.amp(x);
                }
            }
            for(ull x=0;x<q.size();x++)
            {
                e+=norm(q[x]/(double)k-a.v[x])/R;
            }
        }
        double z=k*e/(d*d); // error falls like 1/sqrt(samples)
        printf("   %4d   %12d   %12.4f   %14.0f\n",t,k,sqrt(e),z);
        X.push_back(t);
        Y.push_back(log(z+1/(d*d)));
    }
    double mx=0,my=0,a=0,b=0;
    for(size_t i=0;i<X.size();i++)
    {
        mx+=X[i]/X.size();
        my+=Y[i]/X.size();
    }
    for(size_t i=0;i<X.size();i++)
    {
        a+=(X[i]-mx)*(Y[i]-my);
        b+=(X[i]-mx)*(X[i]-mx);
    }
    printf("   each extra T gate multiplies the samples by %.3f (theory %.3f)\n\n",exp(a/b),L*L);

    n=12;
    cout<<"B. seconds for one amplitude, "<<n<<" qubits, median of 5 circuits"<<endl;
    cout<<"   T gates   split 2^t   sampled, error "<<d<<"   sampled time grew per T gate"<<endl;
    double old=0;
    for(int t=4;t<=48;t+=4)
    {
        int k=(int)((pow(L,2*t)-1)/(d*d))+1;
        vector<double> p,z;
        for(int r=0;r<5;r++)
        {
            vector<Gate> v=rnd(n,t,10);
            double t0=now();
            volatile double o=t<=20?abs(split(Ch(n),v,0,0)):0;
            double t1=now();
            cd q=0;
            for(int i=0;i<k;i++)
            {
                q+=pick(n,v).amp(0);
            }
            o=o+abs(q);
            double t2=now();
            p.push_back(t1-t0);
            z.push_back(t2-t1);
        }
        sort(p.begin(),p.end());
        sort(z.begin(),z.end());
        if(t<=20) printf("   %4d   %11.4f",t,p[2]);
        else printf("   %4d             -",t);
        if(old>0) printf("   %18.4f   %18.3f\n",z[2],pow(z[2]/old,0.25));
        else printf("   %18.4f                    -\n",z[2]);
        fflush(stdout);
        old=z[2];
    }
}

int run(string f,string x)
{
    ifstream in(f);
    if(!in)
    {
        cout<<"cannot open "<<f<<endl;
        return 1;
    }
    int n;
    in>>n;
    if(!in||n<1||n>63||(int)x.size()!=n)
    {
        cout<<"first line of the file is the number of qubits (1 to 63); BITS needs one digit per qubit"<<endl;
        return 1;
    }
    vector<Gate> v;
    char g;
    int t=0;
    while(in>>g)
    {
        Gate q={g,0,0};
        in>>q.a;
        if(g=='C'||g=='Z') in>>q.b;
        bool two=g=='C'||g=='Z';
        if(!in||!strchr("HSTCZ",g)||q.a<0||q.a>=n||q.b<0||q.b>=n||(two&&q.a==q.b))
        {
            cout<<"bad gate number "<<v.size()+1<<endl;
            return 1;
        }
        t+=g=='T';
        v.push_back(q);
    }
    ull b=0;
    for(int i=0;i<n;i++)
    {
        if(x[i]=='1') b|=1ull<<i;
    }
    cout<<n<<" qubits, "<<v.size()<<" gates, "<<t<<" T gates"<<endl;
    if(t<=22)
    {
        cd a=split(Ch(n),v,0,b);
        printf("exact amplitude    %.6f %+.6fi   probability %.6f\n",a.real(),a.imag(),norm(a));
    }
    double kk=pow(L,2*t)/(0.02*0.02);
    int k=(int)min(kk,2e6);
    cd a=0;
    for(int i=0;i<k;i++)
    {
        a+=pick(n,v).amp(b);
    }
    a/=(double)k;
    printf("sampled amplitude  %.6f %+.6fi   from %d random Clifford circuits\n",a.real(),a.imag(),k);
    return 0;
}

int main(int c,char **a)
{
    string m=c>1?a[1]:"";
    if(m=="check") return check();
    if(m=="cost")
    {
        cost();
        return 0;
    }
    if(m=="run"&&c==4) return run(a[2],a[3]);
    cout<<"use: tsim check | tsim cost | tsim run FILE BITS"<<endl;
    return 1;
}
