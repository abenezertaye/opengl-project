#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <mmsystem.h>
#include <gl/GL.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#pragma comment(lib, "opengl32.lib")
#pragma comment(lib, "winmm.lib")

namespace {

constexpr float PI = 3.14159265358979323846f;
constexpr int TEX_SIZE = 128;

// ── tiny math ────────────────────────────────────────────────────────────────
struct Vec2 { float x=0,z=0; };
struct Vec3 { float x=0,y=0,z=0; };
struct Color { float r=1,g=1,b=1; };

Vec3 add(Vec3 a,Vec3 b){return{a.x+b.x,a.y+b.y,a.z+b.z};}
Vec3 sub(Vec3 a,Vec3 b){return{a.x-b.x,a.y-b.y,a.z-b.z};}
Vec3 mul(Vec3 a,float s){return{a.x*s,a.y*s,a.z*s};}
float clampf(float v,float lo,float hi){return std::max(lo,std::min(hi,v));}
float lerp(float a,float b,float t){return a+(b-a)*t;}
Color lerpC(Color a,Color b,float t){return{lerp(a.r,b.r,t),lerp(a.g,b.g,t),lerp(a.b,b.b,t)};}

float rand01(int x,int y,int salt){
    std::uint32_t n=static_cast<std::uint32_t>(x*374761393u+y*668265263u+salt*2246822519u);
    n=(n^(n>>13u))*1274126177u;
    return static_cast<float>((n^(n>>16u))&0xffffu)/65535.0f;
}

// Harari city colors from the reference photo
Color HARARI_COLORS[] = {
    {0.20f, 0.72f, 0.70f},  // teal
    {0.18f, 0.65f, 0.62f},  // deep teal
    {0.25f, 0.75f, 0.68f},  // aqua
    {0.82f, 0.65f, 0.22f},  // golden yellow
    {0.85f, 0.72f, 0.28f},  // warm yellow
    {0.88f, 0.45f, 0.18f},  // orange
    {0.80f, 0.38f, 0.22f},  // burnt orange
    {0.65f, 0.52f, 0.38f},  // sandstone
    {0.72f, 0.58f, 0.42f},  // warm stone
    {0.60f, 0.45f, 0.32f},  // terracotta
    {0.78f, 0.30f, 0.28f},  // rust red
    {0.85f, 0.85f, 0.80f},  // white plaster
    {0.90f, 0.88f, 0.82f},  // cream
    {0.42f, 0.62f, 0.35f},  // olive green
    {0.30f, 0.50f, 0.72f},  // blue
    {0.55f, 0.40f, 0.65f},  // purple
};
constexpr int NUM_COLORS = 16;

// ── data structs ─────────────────────────────────────────────────────────────
struct TextureSet {
    GLuint plaster=0, stone=0, street=0, wood=0, roof=0, textile=0, minaret=0;
};

struct House {
    Vec3 pos;
    Vec3 size;
    Color wall;
    Color trim;
    float yaw=0;
    bool shop=false;
    bool hasDome=false;
    int colorIdx=0;
    float terrainY=0; // base terrain height
};

struct Minaret {
    Vec3 pos;
    Color color;
    float height;
    bool twin; // twin towers like the yellow ones
};

struct Walker {
    Vec3 base;
    float routeRadius=1,phase=0,speed=1;
    Color robe,headwrap;
};

struct Lantern {
    Vec3 pos;
    float phase=0;
};

struct App {
    HWND hwnd=nullptr;
    HDC dc=nullptr;
    HGLRC rc=nullptr;
    int width=1280,height=720;
    bool running=true;
    bool keys[256]{};
    bool guidedTour=true;
    bool cycleTime=true;
    bool lanterns=true;
    bool audio=true;
    bool audioStarted=false;
    float time=0;
    float dayPhase=0.62f; // start near golden hour
    Vec3 camera{0,18,55};
    float yaw=180,pitch=-18;
    TextureSet textures;
    GLuint fontBase=0;
    bool fontReady=false;
    std::vector<Vec2> wall;
    std::vector<House> houses;
    std::vector<Minaret> minarets;
    std::vector<Walker> walkers;
    std::vector<Lantern> lamps;
    std::vector<std::uint8_t> waveData;
    std::string audioPath;
    // terrain heightmap (simple hill)
    float terrain[81][81]{};
} g;

// ── terrain ──────────────────────────────────────────────────────────────────
float terrainHeight(float wx, float wz) {
    // Harar sits on a hill — simulate that
    float dist = std::sqrt(wx*wx + wz*wz);
    float hill = std::max(0.0f, 8.0f - dist * 0.18f);
    // add some noise
    float n = rand01(static_cast<int>(wx*0.3f), static_cast<int>(wz*0.3f), 5) * 0.8f;
    return hill + n;
}

// ── texture generation ────────────────────────────────────────────────────────
void makeMipmaps(const std::vector<std::uint8_t>& pixels, int w, int h) {
    std::vector<std::uint8_t> cur = pixels;
    int cw=w, ch=h, level=0;
    while (cw>=1 && ch>=1) {
        glTexImage2D(GL_TEXTURE_2D,level,GL_RGB,cw,ch,0,GL_RGB,GL_UNSIGNED_BYTE,cur.data());
        if(cw==1&&ch==1) break;
        int nw=std::max(1,cw/2), nh=std::max(1,ch/2);
        std::vector<std::uint8_t> next(nw*nh*3);
        for(int y=0;y<nh;++y) for(int x=0;x<nw;++x) for(int c=0;c<3;++c){
            int s=0;
            for(int oy=0;oy<2;++oy) for(int ox=0;ox<2;++ox)
                s+=cur[(std::min(ch-1,y*2+oy)*cw+std::min(cw-1,x*2+ox))*3+c];
            next[(y*nw+x)*3+c]=static_cast<std::uint8_t>(s/4);
        }
        cur.swap(next); cw=nw; ch=nh; ++level;
    }
}

GLuint makeTexture(Color base, Color accent, int salt, bool mortar, bool rough=false) {
    int sz=TEX_SIZE;
    std::vector<std::uint8_t> px(sz*sz*3);
    for(int y=0;y<sz;++y) for(int x=0;x<sz;++x){
        float n=rand01(x,y,salt)*0.20f-0.10f;
        float coarse=rand01(x/8,y/8,salt+3)*0.12f;
        bool line=mortar&&((x%16==0)||(y%12==0));
        float mix=line?0.70f:(rough?0.30f*rand01(x/3,y/3,salt+9):0.18f*rand01(x/4,y/4,salt+9));
        Color c{
            clampf(base.r+n+coarse+(accent.r-base.r)*mix,0,1),
            clampf(base.g+n+coarse+(accent.g-base.g)*mix,0,1),
            clampf(base.b+n+coarse+(accent.b-base.b)*mix,0,1)
        };
        int i=(y*sz+x)*3;
        px[i+0]=static_cast<std::uint8_t>(c.r*255);
        px[i+1]=static_cast<std::uint8_t>(c.g*255);
        px[i+2]=static_cast<std::uint8_t>(c.b*255);
    }
    GLuint id=0;
    glGenTextures(1,&id);
    glBindTexture(GL_TEXTURE_2D,id);
    glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,GL_LINEAR_MIPMAP_LINEAR);
    glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAG_FILTER,GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_S,GL_REPEAT);
    glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_T,GL_REPEAT);
    makeMipmaps(px,sz,sz);
    return id;
}

GLuint makeColoredWallTexture(Color base, int salt) {
    // painted plaster — colorful like Harari houses
    int sz=TEX_SIZE;
    std::vector<std::uint8_t> px(sz*sz*3);
    for(int y=0;y<sz;++y) for(int x=0;x<sz;++x){
        float n=(rand01(x,y,salt)-0.5f)*0.10f;
        float streak=rand01(x/2,y/16,salt+7)*0.06f; // paint streaks
        Color c{clampf(base.r+n+streak,0,1),clampf(base.g+n+streak,0,1),clampf(base.b+n+streak,0,1)};
        int i=(y*sz+x)*3;
        px[i+0]=static_cast<std::uint8_t>(c.r*255);
        px[i+1]=static_cast<std::uint8_t>(c.g*255);
        px[i+2]=static_cast<std::uint8_t>(c.b*255);
    }
    GLuint id=0;
    glGenTextures(1,&id);
    glBindTexture(GL_TEXTURE_2D,id);
    glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,GL_LINEAR_MIPMAP_LINEAR);
    glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAG_FILTER,GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_S,GL_REPEAT);
    glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_T,GL_REPEAT);
    makeMipmaps(px,sz,sz);
    return id;
}

// ── draw helpers ──────────────────────────────────────────────────────────────
void setMaterial(Color d, float emission=0) {
    GLfloat diff[4]{d.r,d.g,d.b,1};
    GLfloat amb[4]{d.r*0.4f,d.g*0.4f,d.b*0.4f,1};
    GLfloat em[4]{d.r*emission,d.g*emission,d.b*emission,1};
    glMaterialfv(GL_FRONT_AND_BACK,GL_DIFFUSE,diff);
    glMaterialfv(GL_FRONT_AND_BACK,GL_AMBIENT,amb);
    glMaterialfv(GL_FRONT_AND_BACK,GL_EMISSION,em);
}

void cube(float sx,float sy,float sz,GLuint tex,float ts=1){
    if(tex){glEnable(GL_TEXTURE_2D);glBindTexture(GL_TEXTURE_2D,tex);}
    else glDisable(GL_TEXTURE_2D);
    float x=sx*.5f,y=sy*.5f,z=sz*.5f;
    float tx=sx*ts,ty=sy*ts,tz=sz*ts;
    glBegin(GL_QUADS);
    // front
    glNormal3f(0,0,1);
    glTexCoord2f(0,0);glVertex3f(-x,-y,z);glTexCoord2f(tx,0);glVertex3f(x,-y,z);
    glTexCoord2f(tx,ty);glVertex3f(x,y,z);glTexCoord2f(0,ty);glVertex3f(-x,y,z);
    // back
    glNormal3f(0,0,-1);
    glTexCoord2f(0,0);glVertex3f(x,-y,-z);glTexCoord2f(tx,0);glVertex3f(-x,-y,-z);
    glTexCoord2f(tx,ty);glVertex3f(-x,y,-z);glTexCoord2f(0,ty);glVertex3f(x,y,-z);
    // right
    glNormal3f(1,0,0);
    glTexCoord2f(0,0);glVertex3f(x,-y,z);glTexCoord2f(tz,0);glVertex3f(x,-y,-z);
    glTexCoord2f(tz,ty);glVertex3f(x,y,-z);glTexCoord2f(0,ty);glVertex3f(x,y,z);
    // left
    glNormal3f(-1,0,0);
    glTexCoord2f(0,0);glVertex3f(-x,-y,-z);glTexCoord2f(tz,0);glVertex3f(-x,-y,z);
    glTexCoord2f(tz,ty);glVertex3f(-x,y,z);glTexCoord2f(0,ty);glVertex3f(-x,y,-z);
    // top
    glNormal3f(0,1,0);
    glTexCoord2f(0,0);glVertex3f(-x,y,z);glTexCoord2f(tx,0);glVertex3f(x,y,z);
    glTexCoord2f(tx,tz);glVertex3f(x,y,-z);glTexCoord2f(0,tz);glVertex3f(-x,y,-z);
    // bottom
    glNormal3f(0,-1,0);
    glTexCoord2f(0,0);glVertex3f(-x,-y,-z);glTexCoord2f(tx,0);glVertex3f(x,-y,-z);
    glTexCoord2f(tx,tz);glVertex3f(x,-y,z);glTexCoord2f(0,tz);glVertex3f(-x,-y,z);
    glEnd();
    glDisable(GL_TEXTURE_2D);
}

void drawCylinder(float r,float h,int sides,GLuint tex=0,float ts=1){
    if(tex){glEnable(GL_TEXTURE_2D);glBindTexture(GL_TEXTURE_2D,tex);}
    glBegin(GL_QUAD_STRIP);
    for(int i=0;i<=sides;++i){
        float a=i*2.0f*PI/sides;
        float cx=std::cos(a)*r, cz=std::sin(a)*r;
        glNormal3f(std::cos(a),0,std::sin(a));
        glTexCoord2f(i/(float)sides*ts,0);glVertex3f(cx,0,cz);
        glTexCoord2f(i/(float)sides*ts,h*ts);glVertex3f(cx,h,cz);
    }
    glEnd();
    // top cap
    glBegin(GL_TRIANGLE_FAN);
    glNormal3f(0,1,0);
    glTexCoord2f(0.5f,0.5f);glVertex3f(0,h,0);
    for(int i=0;i<=sides;++i){
        float a=i*2.0f*PI/sides;
        glTexCoord2f(std::cos(a)*.5f+.5f,std::sin(a)*.5f+.5f);
        glVertex3f(std::cos(a)*r,h,std::sin(a)*r);
    }
    glEnd();
    glDisable(GL_TEXTURE_2D);
}

void drawDome(float r, int stacks, int slices, Color c) {
    setMaterial(c);
    glDisable(GL_TEXTURE_2D);
    for(int i=0;i<stacks;++i){
        float a0=i*PI/(2.0f*stacks);
        float a1=(i+1)*PI/(2.0f*stacks);
        glBegin(GL_QUAD_STRIP);
        for(int j=0;j<=slices;++j){
            float b=j*2.0f*PI/slices;
            for(int k=0;k<2;++k){
                float a=k?a1:a0;
                float x=std::cos(b)*std::cos(a)*r;
                float y=std::sin(a)*r;
                float z=std::sin(b)*std::cos(a)*r;
                glNormal3f(x/r,y/r,z/r);
                glVertex3f(x,y,z);
            }
        }
        glEnd();
    }
}

void drawCone(float r, float h, int sides, Color c) {
    setMaterial(c);
    glDisable(GL_TEXTURE_2D);
    glBegin(GL_TRIANGLE_FAN);
    glNormal3f(0,1,0);
    glVertex3f(0,h,0);
    for(int i=0;i<=sides;++i){
        float a=i*2.0f*PI/sides;
        float nx=std::cos(a), nz=std::sin(a);
        glNormal3f(nx*0.8f,0.6f,nz*0.8f);
        glVertex3f(nx*r,0,nz*r);
    }
    glEnd();
}

// ── perspective ───────────────────────────────────────────────────────────────
void perspective(float fovY,float aspect,float zN,float zF){
    float fH=std::tan(fovY*PI/360.0f)*zN;
    float fW=fH*aspect;
    glFrustum(-fW,fW,-fH,fH,zN,zF);
}

// ── HUD text ──────────────────────────────────────────────────────────────────
void drawText(float x,float y,const char* text){
    if(!g.fontReady) return;
    glMatrixMode(GL_PROJECTION);glPushMatrix();glLoadIdentity();
    glOrtho(0,g.width,g.height,0,-1,1);
    glMatrixMode(GL_MODELVIEW);glPushMatrix();glLoadIdentity();
    glDisable(GL_LIGHTING);glDisable(GL_DEPTH_TEST);
    // shadow
    glColor3f(0,0,0);
    glRasterPos2f(x+2,y+2);
    glListBase(g.fontBase);
    glCallLists(static_cast<GLsizei>(std::strlen(text)),GL_UNSIGNED_BYTE,text);
    // text
    glColor3f(0.98f,0.90f,0.70f);
    glRasterPos2f(x,y);
    glCallLists(static_cast<GLsizei>(std::strlen(text)),GL_UNSIGNED_BYTE,text);
    glEnable(GL_DEPTH_TEST);glEnable(GL_LIGHTING);
    glPopMatrix();glMatrixMode(GL_PROJECTION);glPopMatrix();
    glMatrixMode(GL_MODELVIEW);
}

// ── init geometry ─────────────────────────────────────────────────────────────
void initGeometry() {
    // Jugol wall — elliptical perimeter
    g.wall = {
        {-44,-30},{-26,-48},{8,-46},{34,-32},{48,-8},
        {42,20},{18,42},{-14,46},{-40,28},{-54,-2}
    };

    // Dense organic housing grid — like real Harar with hillside terrain
    for(int row=-9;row<=9;++row){
        for(int col=-9;col<=9;++col){
            // organic jitter for non-grid feel
            float jx=(rand01(col,row,1)-0.5f)*3.5f;
            float jz=(rand01(col,row,2)-0.5f)*3.2f;
            Vec3 p{col*5.8f+jx, 0, row*5.6f+jz};

            float dist=std::sqrt(p.x*p.x+p.z*p.z);
            if(dist>46.0f) continue; // outside wall
            // leave space for main plaza and streets
            if(std::abs(p.x)<4.5f&&std::abs(p.z)<4.0f) continue;
            if(std::abs(p.x)<2.2f&&dist<35.0f) continue; // main north-south street
            if(std::abs(p.z)<1.8f&&dist<30.0f) continue; // main east-west street

            float ty=terrainHeight(p.x,p.z);
            p.y=ty;

            float sx=2.8f+rand01(col,row,3)*2.4f;
            float sz=2.6f+rand01(col,row,4)*2.2f;
            float sy=2.5f+rand01(col,row,5)*2.8f;

            int ci=static_cast<int>(rand01(col,row,6)*NUM_COLORS)%NUM_COLORS;
            int ti=(ci+2+static_cast<int>(rand01(col,row,8)*4))%NUM_COLORS;
            bool shop=rand01(col,row,7)>0.75f;
            bool dome=rand01(col,row,9)>0.90f; // few houses have small domes

            g.houses.push_back({p,{sx,sy,sz},HARARI_COLORS[ci],HARARI_COLORS[ti],
                rand01(col,row,10)*360.0f,shop,dome,ci,ty});
        }
    }

    // Minarets — placed at strategic positions like the reference image
    // Green minaret (mosque)
    g.minarets.push_back({
        {-8.0f, terrainHeight(-8,5)+0.1f, 5.0f},
        {0.22f,0.68f,0.28f}, 12.0f, false
    });
    // Twin yellow minarets (the iconic ones in the photo)
    g.minarets.push_back({
        {10.0f, terrainHeight(10,8)+0.1f, 8.0f},
        {0.92f,0.78f,0.15f}, 14.0f, true
    });
    // Another minaret
    g.minarets.push_back({
        {-18.0f, terrainHeight(-18,-5)+0.1f, -5.0f},
        {0.85f,0.85f,0.80f}, 10.0f, false
    });

    // Walkers — spread through streets
    for(int i=0;i<32;++i){
        float a=i*2.0f*PI/32.0f;
        float r=4.0f+rand01(i,0,15)*30.0f;
        Color robe=HARARI_COLORS[static_cast<int>(rand01(i,1,20)*NUM_COLORS)%NUM_COLORS];
        Color head={0.95f,0.92f,0.85f};
        if(rand01(i,2,21)>0.5f) head={0.08f,0.08f,0.08f};
        g.walkers.push_back({
            {std::cos(a)*r,terrainHeight(std::cos(a)*r,std::sin(a)*r),std::sin(a)*r},
            1.8f+rand01(i,3,22)*3.5f,
            rand01(i,4,23)*6.0f,
            0.3f+rand01(i,5,24)*0.6f,
            robe, head
        });
    }

    // Lanterns along streets
    for(int i=0;i<36;++i){
        float a=i*2.0f*PI/36.0f;
        float r=(i%4==0)?36.0f:(6.0f+static_cast<float>(i%8)*3.8f);
        float px=std::cos(a)*r, pz=std::sin(a)*r;
        g.lamps.push_back({{px,terrainHeight(px,pz)+2.6f,pz},rand01(i,0,30)*6.0f});
    }
}

// ── textures ──────────────────────────────────────────────────────────────────
void initTextures() {
    g.textures.plaster=makeTexture({0.70f,0.60f,0.45f},{0.88f,0.82f,0.68f},11,false);
    g.textures.stone=makeTexture({0.42f,0.36f,0.30f},{0.60f,0.55f,0.46f},21,true);
    g.textures.street=makeTexture({0.38f,0.32f,0.24f},{0.55f,0.48f,0.36f},31,true,true);
    g.textures.wood=makeTexture({0.30f,0.16f,0.08f},{0.52f,0.28f,0.12f},41,false);
    g.textures.roof=makeTexture({0.36f,0.26f,0.18f},{0.58f,0.42f,0.28f},51,false,true);
    g.textures.textile=makeTexture({0.62f,0.10f,0.08f},{0.08f,0.35f,0.50f},61,false);
    g.textures.minaret=makeTexture({0.88f,0.86f,0.80f},{0.72f,0.68f,0.58f},71,false);
}

// ── audio ─────────────────────────────────────────────────────────────────────
void initAudio(){
    constexpr int SR=22050, SEC=10, N=SR*SEC, DB=N*2, HB=44;
    g.waveData.assign(HB+DB,0);
    auto p16=[&](int o,std::uint16_t v){g.waveData[o]=v&255;g.waveData[o+1]=(v>>8)&255;};
    auto p32=[&](int o,std::uint32_t v){g.waveData[o]=v&255;g.waveData[o+1]=(v>>8)&255;g.waveData[o+2]=(v>>16)&255;g.waveData[o+3]=(v>>24)&255;};
    std::memcpy(g.waveData.data(),"RIFF",4);p32(4,36+DB);
    std::memcpy(g.waveData.data()+8,"WAVEfmt ",8);p32(16,16);p16(20,1);p16(22,1);
    p32(24,SR);p32(28,SR*2);p16(32,2);p16(34,16);
    std::memcpy(g.waveData.data()+36,"data",4);p32(40,DB);
    for(int i=0;i<N;++i){
        float t=static_cast<float>(i)/SR;
        float mkt=std::sin(2*PI*145*t)*0.04f+std::sin(2*PI*233*t)*0.03f+std::sin(2*PI*180*t)*0.025f;
        float city=std::sin(2*PI*392*t)*(0.015f+0.015f*std::sin(2*PI*0.17f*t));
        float azan=0;
        if(std::fmod(t,8.0f)<0.8f) azan=std::sin(2*PI*440*t*std::pow(1.001f,(float)i))*0.06f*std::exp(-std::fmod(t,8.0f)*1.5f);
        float beat=std::fmod(t*2.1f,1.0f);
        float steps=(beat<0.055f)?(1.0f-beat/0.055f)*0.18f*(rand01(i,2,70)-0.5f):0.0f;
        float noise=(rand01(i,7,71)-0.5f)*0.04f;
        float v=clampf(mkt+city+azan+steps+noise,-0.7f,0.7f);
        std::int16_t s=static_cast<std::int16_t>(v*32767);
        g.waveData[HB+i*2]=s&255;g.waveData[HB+i*2+1]=(s>>8)&255;
    }
    char tp[MAX_PATH]{},fp[MAX_PATH]{};
    if(GetTempPathA(MAX_PATH,tp)&&GetTempFileNameA(tp,"hjg",0,fp)){
        std::string wp=fp;
        auto dot=wp.find_last_of('.');
        if(dot!=std::string::npos){wp=wp.substr(0,dot)+".wav";MoveFileA(fp,wp.c_str());}
        HANDLE f=CreateFileA(wp.c_str(),GENERIC_WRITE,0,nullptr,CREATE_ALWAYS,FILE_ATTRIBUTE_TEMPORARY,nullptr);
        if(f!=INVALID_HANDLE_VALUE){
            DWORD wr=0;WriteFile(f,g.waveData.data(),static_cast<DWORD>(g.waveData.size()),&wr,nullptr);CloseHandle(f);
            if(wr==g.waveData.size()) g.audioPath=wp;
        }
    }
}

void startAudio(){if(!g.audio||g.audioStarted||g.audioPath.empty())return;PlaySoundA(g.audioPath.c_str(),nullptr,SND_FILENAME|SND_ASYNC|SND_LOOP);g.audioStarted=true;}
void stopAudio(){PlaySoundA(nullptr,nullptr,0);g.audioStarted=false;}

// ── draw scene elements ───────────────────────────────────────────────────────
void drawTerrain(){
    // Draw undulating terrain with street texture
    int steps=60;
    float range=90.0f;
    float step=range*2.0f/steps;
    glEnable(GL_TEXTURE_2D);
    glBindTexture(GL_TEXTURE_2D,g.textures.street);
    setMaterial({0.48f,0.40f,0.30f});
    for(int row=0;row<steps;++row){
        float z0=-range+row*step;
        float z1=z0+step;
        glBegin(GL_TRIANGLE_STRIP);
        for(int col=0;col<=steps;++col){
            float x=-range+col*step;
            float y0=terrainHeight(x,z0);
            float y1=terrainHeight(x,z1);
            float ts=0.12f;
            glNormal3f(0,1,0);
            glTexCoord2f(x*ts,z0*ts);glVertex3f(x,y0,z0);
            glTexCoord2f(x*ts,z1*ts);glVertex3f(x,y1,z1);
        }
        glEnd();
    }
    glDisable(GL_TEXTURE_2D);
}

void drawWall(){
    setMaterial({0.52f,0.46f,0.38f});
    for(size_t i=0;i<g.wall.size();++i){
        Vec2 a=g.wall[i];
        Vec2 b=g.wall[(i+1)%g.wall.size()];
        float dx=b.x-a.x,dz=b.z-a.z;
        float len=std::sqrt(dx*dx+dz*dz);
        float yw=std::atan2(dx,dz)*180.0f/PI;
        float mx=(a.x+b.x)*.5f,mz=(a.z+b.z)*.5f;
        float ty=terrainHeight(mx,mz);
        glPushMatrix();
        glTranslatef(mx,ty+2.8f,mz);
        glRotatef(yw,0,1,0);
        cube(3.2f,5.6f,len,g.textures.stone,0.14f);
        glTranslatef(0,3.2f,0);
        cube(3.7f,0.9f,len,g.textures.stone,0.14f);
        // crenellations
        int cren=static_cast<int>(len/2.5f);
        for(int c=0;c<cren;++c){
            float cx=-len*.5f+(c+.5f)*(len/cren);
            glPushMatrix();
            glTranslatef(0,0.7f,cx);
            cube(3.8f,1.0f,1.4f,g.textures.stone,0.14f);
            glPopMatrix();
        }
        glPopMatrix();
    }

    // 5 city gates
    const char* gateNames[]={"Argob Bari","Sanga Gate","Asmadin Bari","Fallana Gate","Erer Gate"};
    int gi[]={0,2,4,6,8};
    for(int k=0;k<5;++k){
        Vec2 a=g.wall[gi[k]];
        Vec2 b=g.wall[(gi[k]+1)%g.wall.size()];
        float yw=std::atan2(b.x-a.x,b.z-a.z)*180.0f/PI;
        float mx=(a.x+b.x)*.5f,mz=(a.z+b.z)*.5f;
        float ty=terrainHeight(mx,mz);
        glPushMatrix();
        glTranslatef(mx,ty+3.0f,mz);
        glRotatef(yw,0,1,0);
        setMaterial({0.46f,0.38f,0.30f});
        cube(9.0f,6.0f,4.0f,g.textures.stone,0.13f);
        // arch top
        setMaterial({0.38f,0.30f,0.24f});
        glTranslatef(0,3.5f,2.1f);
        cube(4.2f,0.9f,0.4f,g.textures.stone,0.13f);
        // gate doors
        setMaterial({0.18f,0.10f,0.05f});
        glTranslatef(0,-4.0f,0);
        cube(4.0f,3.2f,0.4f,g.textures.wood,0.3f);
        glPopMatrix();
        (void)gateNames;
    }
}

void drawHarariHouse(const House& h){
    glPushMatrix();
    glTranslatef(h.pos.x, h.pos.y+h.size.y*.5f, h.pos.z);
    glRotatef(h.yaw,0,1,0);

    setMaterial(h.wall);
    cube(h.size.x,h.size.y,h.size.z,g.textures.plaster,0.4f);

    // flat Harari roof with parapet
    setMaterial({h.wall.r*.7f,h.wall.g*.7f,h.wall.b*.7f});
    glPushMatrix();
    glTranslatef(0,h.size.y*.5f+0.15f,0);
    cube(h.size.x+0.3f,0.28f,h.size.z+0.3f,g.textures.roof,0.3f);
    // parapet walls (low walls around flat roof edge)
    setMaterial(h.wall);
    for(int side=0;side<4;++side){
        glPushMatrix();
        float px=0,pz=0;
        float sw=h.size.x+0.3f,sd=h.size.z+0.3f;
        if(side==0){pz=sd*.5f;cube(sw,0.55f,0.22f,0);}
        else if(side==1){pz=-sd*.5f;cube(sw,0.55f,0.22f,0);}
        else if(side==2){px=sw*.5f;cube(0.22f,0.55f,sd,0);}
        else{px=-sw*.5f;cube(0.22f,0.55f,sd,0);}
        glTranslatef(px,0,pz);
        cube(0,0,0,0); // just to use px,pz
        glPopMatrix();
        // redo properly
        glPushMatrix();
        if(side==0) glTranslatef(0,0.28f,sd*.5f);
        else if(side==1) glTranslatef(0,0.28f,-sd*.5f);
        else if(side==2) glTranslatef(sw*.5f,0.28f,0);
        else glTranslatef(-sw*.5f,0.28f,0);
        if(side<2) cube(sw,0.55f,0.20f,0);
        else cube(0.20f,0.55f,sd,0);
        glPopMatrix();
    }
    glPopMatrix();

    // small dome on some houses
    if(h.hasDome){
        glPushMatrix();
        glTranslatef(0,h.size.y*.5f+0.28f,0);
        drawDome(std::min(h.size.x,h.size.z)*.35f,6,16,h.wall);
        glPopMatrix();
    }

    // colored trim band
    setMaterial(h.trim);
    glPushMatrix();
    glTranslatef(0,h.size.y*.18f,h.size.z*.5f+0.02f);
    cube(h.size.x+0.05f,0.22f,0.08f,0);
    glPopMatrix();

    // wooden door frame
    setMaterial({0.22f,0.12f,0.05f});
    glPushMatrix();
    glTranslatef(0,-h.size.y*.2f,h.size.z*.5f+0.04f);
    cube(1.10f,2.0f,0.14f,g.textures.wood,0.4f);
    glPopMatrix();

    // arched doorway top (semi-circle suggestion)
    setMaterial(h.trim);
    glPushMatrix();
    glTranslatef(0,-h.size.y*.2f+1.0f,h.size.z*.5f+0.05f);
    cube(1.10f,0.36f,0.12f,0);
    glPopMatrix();

    // windows
    for(int i=-1;i<=1;i+=2){
        setMaterial({0.15f,0.25f,0.40f}); // blue window
        glPushMatrix();
        glTranslatef(i*h.size.x*.28f,h.size.y*.15f,h.size.z*.5f+0.04f);
        cube(0.68f,0.68f,0.10f,0);
        glPopMatrix();
        // window trim
        setMaterial(h.trim);
        glPushMatrix();
        glTranslatef(i*h.size.x*.28f,h.size.y*.15f,h.size.z*.5f+0.06f);
        cube(0.80f,0.80f,0.06f,0);
        glPopMatrix();
    }

    // shop awning
    if(h.shop){
        setMaterial(HARARI_COLORS[static_cast<int>(h.colorIdx*3+2)%NUM_COLORS]);
        glPushMatrix();
        glTranslatef(0,-h.size.y*.38f,h.size.z*.5f+0.30f);
        glRotatef(-18,1,0,0);
        cube(h.size.x*.9f,0.06f,0.90f,g.textures.textile,0.6f);
        glPopMatrix();
        // support poles
        setMaterial({0.28f,0.18f,0.08f});
        for(int p=-1;p<=1;p+=2){
            glPushMatrix();
            glTranslatef(p*h.size.x*.35f,-h.size.y*.38f+0.15f,h.size.z*.5f+0.75f);
            cube(0.08f,0.90f,0.08f,0);
            glPopMatrix();
        }
    }
    glPopMatrix();
}

void drawMinaret(const Minaret& m){
    glPushMatrix();
    glTranslatef(m.pos.x,m.pos.y,m.pos.z);

    if(m.twin){
        // Twin towers — like the yellow ones in the photo
        float sep=2.2f;
        for(int s=-1;s<=1;s+=2){
            glPushMatrix();
            glTranslatef(s*sep,0,0);
            setMaterial(m.color);
            drawCylinder(0.85f,m.height,18,g.textures.minaret,0.4f);
            // balcony
            setMaterial({m.color.r*.8f,m.color.g*.8f,m.color.b*.8f});
            glTranslatef(0,m.height*.7f,0);
            drawCylinder(1.15f,0.30f,18);
            // upper shaft
            setMaterial(m.color);
            glTranslatef(0,0.30f,0);
            drawCylinder(0.60f,m.height*.28f,18,g.textures.minaret,0.4f);
            // pointed top
            glTranslatef(0,m.height*.28f,0);
            drawCone(0.60f,1.8f,18,m.color);
            // finial
            glTranslatef(0,1.8f,0);
            drawCylinder(0.12f,0.6f,8);
            glPopMatrix();
        }
        // connecting base
        setMaterial(m.color);
        glTranslatef(0,0,0);
        cube(sep*2+1.7f,m.height*.25f,2.4f,g.textures.stone,0.2f);
    } else {
        // Single minaret
        setMaterial(m.color);
        drawCylinder(0.75f,m.height,18,g.textures.minaret,0.4f);
        // balcony ring
        setMaterial({m.color.r*.75f,m.color.g*.75f,m.color.b*.75f});
        glTranslatef(0,m.height*.65f,0);
        drawCylinder(1.05f,0.28f,18);
        // upper
        setMaterial(m.color);
        glTranslatef(0,0.28f,0);
        drawCylinder(0.52f,m.height*.30f,18,g.textures.minaret,0.4f);
        // crescent top
        glTranslatef(0,m.height*.30f,0);
        drawCone(0.52f,1.5f,18,m.color);
    }
    glPopMatrix();
}

void drawMarket(){
    // Central market stalls arranged in arc
    for(int i=0;i<14;++i){
        float a=i*2.0f*PI/14.0f;
        float r=5.5f+(i%2)*2.8f;
        float px=std::cos(a)*r,pz=std::sin(a)*r;
        float ty=terrainHeight(px,pz);
        glPushMatrix();
        glTranslatef(px,ty+0.55f,pz);
        glRotatef(-a*180.0f/PI,0,1,0);
        setMaterial({0.32f,0.18f,0.09f});
        cube(2.6f,0.5f,1.4f,g.textures.wood,0.4f);
        // goods on table
        Color goods=HARARI_COLORS[i%NUM_COLORS];
        setMaterial(goods);
        glTranslatef(0,0.38f,0);
        cube(2.0f,0.25f,0.9f,g.textures.textile,0.7f);
        // awning
        Color awning=HARARI_COLORS[(i+3)%NUM_COLORS];
        setMaterial(awning);
        glTranslatef(0,0.55f,0);
        glRotatef(-12,1,0,0);
        cube(2.5f,0.06f,1.3f,g.textures.textile,0.5f);
        glPopMatrix();
    }
    // center fountain/well
    float ty=terrainHeight(0,0);
    glPushMatrix();
    glTranslatef(0,ty+0.3f,0);
    setMaterial({0.45f,0.38f,0.32f});
    drawCylinder(1.6f,0.55f,20,g.textures.stone,0.3f);
    setMaterial({0.35f,0.50f,0.65f}); // water
    glTranslatef(0,0.55f,0);
    drawCylinder(1.45f,0.08f,20);
    glPopMatrix();
}

void drawWalker(const Walker& w){
    float a=g.time*w.speed+w.phase;
    float px=w.base.x+std::cos(a)*w.routeRadius;
    float pz=w.base.z+std::sin(a*0.83f)*w.routeRadius;
    float ty=terrainHeight(px,pz);
    float yw=std::atan2(-std::sin(a),std::cos(a))*180.0f/PI;
    float stride=std::sin(g.time*7.0f*w.speed+w.phase)*0.22f;
    float armSwing=std::sin(g.time*7.0f*w.speed+w.phase+PI)*0.18f;

    glPushMatrix();
    glTranslatef(px,ty+0.08f,pz);
    glRotatef(yw,0,1,0);

    // legs
    setMaterial({w.robe.r*.5f,w.robe.g*.5f,w.robe.b*.5f});
    for(int i=-1;i<=1;i+=2){
        glPushMatrix();
        glTranslatef(i*0.14f,0.45f,stride*i);
        cube(0.13f,0.82f,0.13f,0);
        glPopMatrix();
    }
    // body / robe
    setMaterial(w.robe);
    glPushMatrix();
    glTranslatef(0,1.12f,0);
    cube(0.48f,1.4f,0.36f,0);
    glPopMatrix();
    // arms
    for(int i=-1;i<=1;i+=2){
        glPushMatrix();
        glTranslatef(i*0.32f,1.35f,armSwing*i);
        cube(0.13f,0.75f,0.13f,0);
        glPopMatrix();
    }
    // head
    setMaterial({0.55f,0.35f,0.22f});
    glPushMatrix();
    glTranslatef(0,2.05f,0);
    cube(0.32f,0.32f,0.32f,0);
    glPopMatrix();
    // headwrap
    setMaterial(w.headwrap);
    glPushMatrix();
    glTranslatef(0,2.18f,0);
    drawCylinder(0.20f,0.24f,12);
    glPopMatrix();

    glPopMatrix();
}

void drawLantern(const Lantern& l,float night){
    glPushMatrix();
    glTranslatef(l.pos.x,l.pos.y,l.pos.z);
    // pole
    setMaterial({0.12f,0.10f,0.07f});
    cube(0.10f,2.6f,0.10f,0);
    // lamp housing
    float glow=g.lanterns?night*(0.85f+0.15f*std::sin(g.time*4.5f+l.phase)):0;
    glTranslatef(0,1.3f,0);
    setMaterial({1.0f,0.62f,0.22f},glow);
    drawCylinder(0.22f+glow*.04f,0.46f,14);
    // glow halo effect — slightly larger transparent shell
    if(glow>0.1f){
        setMaterial({1.0f,0.55f,0.15f},glow*.3f);
        drawCylinder(0.38f,0.5f,14);
    }
    glPopMatrix();
}

// ── sky / fog ─────────────────────────────────────────────────────────────────
void drawSky(float daylight){
    // Sky gradient — draw a large backdrop
    Color dayTop={0.25f,0.48f,0.78f};
    Color dayHorizon={0.78f,0.62f,0.42f}; // warm Harar horizon
    Color nightTop={0.02f,0.03f,0.10f};
    Color nightHorizon={0.06f,0.04f,0.08f};
    Color top=lerpC(nightTop,dayTop,daylight);
    Color hor=lerpC(nightHorizon,dayHorizon,daylight);

    glDisable(GL_LIGHTING);
    glDisable(GL_DEPTH_TEST);
    glMatrixMode(GL_PROJECTION);glPushMatrix();glLoadIdentity();
    glOrtho(0,1,0,1,-1,1);
    glMatrixMode(GL_MODELVIEW);glPushMatrix();glLoadIdentity();
    glBegin(GL_QUADS);
    glColor3f(hor.r,hor.g,hor.b);glVertex2f(0,0);glVertex2f(1,0);
    glColor3f(top.r,top.g,top.b);glVertex2f(1,1);glVertex2f(0,1);
    glEnd();
    glPopMatrix();glMatrixMode(GL_PROJECTION);glPopMatrix();
    glMatrixMode(GL_MODELVIEW);
    glEnable(GL_DEPTH_TEST);glEnable(GL_LIGHTING);
}

void setupLighting(){
    float daylight=clampf(.5f+.5f*std::sin(g.dayPhase*2*PI),0,1);
    float night=1.0f-daylight;

    // sky color
    Color sky{0.04f+daylight*.42f,0.05f+daylight*.52f,0.08f+daylight*.68f};
    // golden hour tint
    float golden=std::max(0.0f,1.0f-std::abs(daylight-0.65f)*6.0f);
    sky.r=clampf(sky.r+golden*.18f,0,1);
    sky.g=clampf(sky.g+golden*.08f,0,1);
    glClearColor(sky.r,sky.g,sky.b,1);

    GLfloat amb[4]{0.07f+daylight*.28f,0.065f+daylight*.25f,0.08f+daylight*.20f,1};
    glLightModelfv(GL_LIGHT_MODEL_AMBIENT,amb);

    // sun
    float sp=g.dayPhase*2*PI;
    GLfloat sunPos[4]{std::cos(sp)*80.0f,32.0f+daylight*50.0f,std::sin(sp)*80.0f,0};
    // warm golden hour color
    GLfloat sunCol[4]{
        0.30f+daylight*.80f+golden*.25f,
        0.25f+daylight*.72f+golden*.08f,
        0.20f+daylight*.52f-golden*.10f,1
    };
    glEnable(GL_LIGHT0);
    glLightfv(GL_LIGHT0,GL_POSITION,sunPos);
    glLightfv(GL_LIGHT0,GL_DIFFUSE,sunCol);
    glLightfv(GL_LIGHT0,GL_SPECULAR,sunCol);

    // lantern point lights at night
    int lcount=std::min(7,(int)g.lamps.size());
    for(int i=0;i<lcount;++i){
        GLenum light=static_cast<GLenum>(GL_LIGHT1+i);
        if(g.lanterns&&night>0.20f){
            GLfloat lp[4]{g.lamps[i].pos.x,g.lamps[i].pos.y+1,g.lamps[i].pos.z,1};
            float flicker=0.85f+0.15f*std::sin(g.time*4.5f+g.lamps[i].phase);
            GLfloat lc[4]{night*.95f*flicker,night*.48f*flicker,night*.18f*flicker,1};
            glEnable(light);
            glLightfv(light,GL_POSITION,lp);
            glLightfv(light,GL_DIFFUSE,lc);
            glLightf(light,GL_CONSTANT_ATTENUATION,0.7f);
            glLightf(light,GL_LINEAR_ATTENUATION,0.04f);
            glLightf(light,GL_QUADRATIC_ATTENUATION,0.002f);
        } else glDisable(light);
    }
}

// ── camera ────────────────────────────────────────────────────────────────────
void setCamera(float dt){
    if(g.guidedTour){
        float t=g.time*.09f;
        // orbit and gradually descend into the city
        float r=45.0f+6.0f*std::sin(t*1.4f);
        float height=16.0f+4.0f*std::sin(t*1.8f);
        g.camera={std::cos(t)*r,height,std::sin(t)*r};
        g.yaw=std::atan2(-g.camera.x,-g.camera.z)*180.0f/PI;
        g.pitch=-12.0f-5.0f*std::sin(t*1.2f);
        return;
    }
    float yr=g.yaw*PI/180.0f;
    Vec3 fwd{std::sin(yr),0,std::cos(yr)};
    Vec3 right{std::cos(yr),0,-std::sin(yr)};
    float spd=(GetKeyState(VK_SHIFT)&0x8000)?20.0f:8.0f;
    if(g.keys['W'])g.camera=add(g.camera,mul(fwd,spd*dt));
    if(g.keys['S'])g.camera=sub(g.camera,mul(fwd,spd*dt));
    if(g.keys['D'])g.camera=add(g.camera,mul(right,spd*dt));
    if(g.keys['A'])g.camera=sub(g.camera,mul(right,spd*dt));
    if(g.keys['Q'])g.camera.y-=spd*dt;
    if(g.keys['E'])g.camera.y+=spd*dt;
    if(g.keys[VK_LEFT])g.yaw+=65*dt;
    if(g.keys[VK_RIGHT])g.yaw-=65*dt;
    if(g.keys[VK_UP])g.pitch+=45*dt;
    if(g.keys[VK_DOWN])g.pitch-=45*dt;
    g.pitch=clampf(g.pitch,-80,50);
    g.camera.y=clampf(g.camera.y,1.5f,40.0f);
}

// ── main render ───────────────────────────────────────────────────────────────
void drawScene(){
    float daylight=clampf(.5f+.5f*std::sin(g.dayPhase*2*PI),0,1);

    glViewport(0,0,g.width,g.height);
    glClear(GL_COLOR_BUFFER_BIT|GL_DEPTH_BUFFER_BIT);

    // sky backdrop
    drawSky(daylight);

    glMatrixMode(GL_PROJECTION);glLoadIdentity();
    perspective(62.0f,static_cast<float>(g.width)/std::max(1,g.height),0.15f,300.0f);
    glMatrixMode(GL_MODELVIEW);glLoadIdentity();
    glRotatef(g.pitch,1,0,0);
    glRotatef(g.yaw,0,1,0);
    glTranslatef(-g.camera.x,-g.camera.y,-g.camera.z);

    // fog for atmosphere
    GLfloat fogColor[4]{0.55f+daylight*.25f,0.48f+daylight*.22f,0.38f+daylight*.18f,1};
    glFogfv(GL_FOG_COLOR,fogColor);
    glFogf(GL_FOG_START,60.0f);
    glFogf(GL_FOG_END,180.0f);
    glFogi(GL_FOG_MODE,GL_LINEAR);
    glEnable(GL_FOG);

    setupLighting();
    drawTerrain();
    drawWall();
    for(const House& h:g.houses) drawHarariHouse(h);
    for(const Minaret& m:g.minarets) drawMinaret(m);
    drawMarket();
    for(const Walker& w:g.walkers) drawWalker(w);
    for(const Lantern& l:g.lamps) drawLantern(l,1.0f-daylight);

    glDisable(GL_FOG);

    // HUD
    char hud[300];
    float hour=std::fmod(g.dayPhase*24.0f+6.0f,24.0f);
    std::snprintf(hud,sizeof(hud),
        "Harar Jugol  |  %02d:%02d  |  WASD move  |  Arrows look  |  T tour(%s)  N time(%s)  L lights(%s)  M audio(%s)  ESC quit",
        (int)hour,(int)((hour-(int)hour)*60),
        g.guidedTour?"on":"off",g.cycleTime?"on":"off",
        g.lanterns?"on":"off",g.audio?"on":"off");
    drawText(14,22,hud);
    drawText(14,46,"Harar Jugol - UNESCO World Heritage Site, Ethiopia");

    SwapBuffers(g.dc);
}

void update(float dt){
    g.time+=dt;
    if(g.cycleTime) g.dayPhase=std::fmod(g.dayPhase+dt*0.016f,1.0f);
    setCamera(dt);
    if(g.audio&&!g.audioStarted) startAudio();
    if(!g.audio&&g.audioStarted) stopAudio();
}

// ── Win32 boilerplate ─────────────────────────────────────────────────────────
LRESULT CALLBACK wndProc(HWND hwnd,UINT msg,WPARAM wp,LPARAM lp){
    switch(msg){
    case WM_SIZE:g.width=LOWORD(lp);g.height=HIWORD(lp);return 0;
    case WM_CLOSE:g.running=false;DestroyWindow(hwnd);return 0;
    case WM_DESTROY:g.running=false;PostQuitMessage(0);return 0;
    case WM_KEYDOWN:
        if(wp<256){
            if(!g.keys[wp]){
                if(wp==VK_ESCAPE)g.running=false;
                if(wp=='T')g.guidedTour=!g.guidedTour;
                if(wp=='N')g.cycleTime=!g.cycleTime;
                if(wp=='L')g.lanterns=!g.lanterns;
                if(wp=='M'){g.audio=!g.audio;if(!g.audio)stopAudio();}
            }
            g.keys[wp]=true;
        }
        return 0;
    case WM_KEYUP:if(wp<256)g.keys[wp]=false;return 0;
    default:return DefWindowProc(hwnd,msg,wp,lp);
    }
}

bool initWindow(HINSTANCE inst){
    WNDCLASSA wc{};
    wc.style=CS_OWNDC;wc.lpfnWndProc=wndProc;wc.hInstance=inst;
    wc.lpszClassName="HararJugolWnd";wc.hCursor=LoadCursor(nullptr,IDC_ARROW);
    if(!RegisterClassA(&wc))return false;
    DWORD style=WS_OVERLAPPEDWINDOW|WS_VISIBLE;
    RECT r{0,0,g.width,g.height};AdjustWindowRect(&r,style,FALSE);
    g.hwnd=CreateWindowA(wc.lpszClassName,"Harar Jugol - Historic Walled City of Ethiopia",
        style,CW_USEDEFAULT,CW_USEDEFAULT,r.right-r.left,r.bottom-r.top,
        nullptr,nullptr,inst,nullptr);
    if(!g.hwnd)return false;
    g.dc=GetDC(g.hwnd);
    PIXELFORMATDESCRIPTOR pfd{};
    pfd.nSize=sizeof(pfd);pfd.nVersion=1;
    pfd.dwFlags=PFD_DRAW_TO_WINDOW|PFD_SUPPORT_OPENGL|PFD_DOUBLEBUFFER;
    pfd.iPixelType=PFD_TYPE_RGBA;pfd.cColorBits=32;pfd.cDepthBits=24;pfd.iLayerType=PFD_MAIN_PLANE;
    int pf=ChoosePixelFormat(g.dc,&pfd);
    if(!pf||!SetPixelFormat(g.dc,pf,&pfd))return false;
    g.rc=wglCreateContext(g.dc);
    if(!g.rc||!wglMakeCurrent(g.dc,g.rc))return false;
    return true;
}

void initGL(){
    glEnable(GL_DEPTH_TEST);glEnable(GL_LIGHTING);
    glEnable(GL_COLOR_MATERIAL);glEnable(GL_NORMALIZE);
    glShadeModel(GL_SMOOTH);
    glColorMaterial(GL_FRONT_AND_BACK,GL_AMBIENT_AND_DIFFUSE);
    GLfloat spec[4]{0.3f,0.3f,0.3f,1};
    glMaterialfv(GL_FRONT_AND_BACK,GL_SPECULAR,spec);
    glMaterialf(GL_FRONT_AND_BACK,GL_SHININESS,18.0f);
    initTextures();
    initGeometry();
    initAudio();
    g.fontBase=glGenLists(256);
    g.fontReady=g.fontBase!=0&&wglUseFontBitmapsA(g.dc,0,255,g.fontBase);
}

void shutdown(){
    stopAudio();
    if(!g.audioPath.empty()){DeleteFileA(g.audioPath.c_str());g.audioPath.clear();}
    if(g.rc){
        if(g.fontReady){glDeleteLists(g.fontBase,256);g.fontReady=false;}
        wglMakeCurrent(nullptr,nullptr);wglDeleteContext(g.rc);g.rc=nullptr;
    }
    if(g.hwnd&&g.dc){ReleaseDC(g.hwnd,g.dc);g.dc=nullptr;}
}

} // namespace

int WINAPI WinMain(HINSTANCE inst,HINSTANCE,LPSTR,int){
    MessageBoxA(nullptr,"Starting...","Debug",MB_OK);
    if(!initWindow(inst)){
        MessageBoxA(nullptr,"Failed to create OpenGL window.","Harar Jugol",MB_ICONERROR);
        return 1;
    }
    MessageBoxA(nullptr,"Window created!","Debug",MB_OK);
    initGL();
    MessageBoxA(nullptr,"GL initialized!","Debug",MB_OK);
    initGL();
    startAudio();
    LARGE_INTEGER freq{},prev{};
    QueryPerformanceFrequency(&freq);QueryPerformanceCounter(&prev);
    MSG msg{};
    while(g.running){
        while(PeekMessage(&msg,nullptr,0,0,PM_REMOVE)){TranslateMessage(&msg);DispatchMessage(&msg);}
        LARGE_INTEGER now{};QueryPerformanceCounter(&now);
        float dt=clampf(static_cast<float>(now.QuadPart-prev.QuadPart)/static_cast<float>(freq.QuadPart),0,0.05f);
        prev=now;
        update(dt);
        drawScene();
    }
    shutdown();
    return 0;
}