// ============================================================================
// Harar Jugol Heritage City — 3D Visualization
// Modern OpenGL 3.3+ with GLAD | Win32
// UNESCO World Heritage Site, Ethiopia
// ============================================================================
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <glad/glad.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#pragma comment(lib, "opengl32.lib")
#pragma comment(lib, "gdi32.lib")
#pragma comment(lib, "user32.lib")

// ============================================================================
// MATH LIBRARY
// ============================================================================
namespace {

constexpr float PI  = 3.14159265358979323846f;
constexpr float TAU = 6.28318530717958647692f;

struct Vec2 { float x=0, y=0; };
struct Vec3 {
    float x=0, y=0, z=0;
    Vec3 operator+(Vec3 b) const { return {x+b.x, y+b.y, z+b.z}; }
    Vec3 operator-(Vec3 b) const { return {x-b.x, y-b.y, z-b.z}; }
    Vec3 operator*(float s) const { return {x*s, y*s, z*s}; }
    Vec3 operator-() const { return {-x,-y,-z}; }
    Vec3& operator+=(Vec3 b){ x+=b.x; y+=b.y; z+=b.z; return *this; }
};

float dot(Vec3 a, Vec3 b){ return a.x*b.x + a.y*b.y + a.z*b.z; }
Vec3 cross(Vec3 a, Vec3 b){ return {a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x}; }
float length(Vec3 v){ return std::sqrt(dot(v,v)); }
Vec3 normalize(Vec3 v){ float l=length(v); return l>1e-8f? v*(1.0f/l): Vec3{0,1,0}; }
float clampf(float v, float lo, float hi){ return std::max(lo, std::min(hi, v)); }
float lerp(float a, float b, float t){ return a + (b-a)*t; }
float smoothstep(float e0, float e1, float x){
    float t = clampf((x-e0)/(e1-e0), 0.0f, 1.0f);
    return t*t*(3.0f-2.0f*t);
}

// Column-major 4x4 matrix
struct Mat4 {
    float m[16]{};
    static Mat4 identity(){
        Mat4 r{};
        r.m[0]=r.m[5]=r.m[10]=r.m[15]=1;
        return r;
    }
    static Mat4 perspective(float fovY, float aspect, float zN, float zF){
        Mat4 r{};
        float f = 1.0f / std::tan(fovY * 0.5f * PI / 180.0f);
        r.m[0] = f / aspect;
        r.m[5] = f;
        r.m[10] = (zF + zN) / (zN - zF);
        r.m[11] = -1.0f;
        r.m[14] = 2.0f * zF * zN / (zN - zF);
        return r;
    }
    static Mat4 ortho(float l, float r, float b, float t, float n, float f){
        Mat4 o{};
        o.m[0]  = 2.0f/(r-l);
        o.m[5]  = 2.0f/(t-b);
        o.m[10] = -2.0f/(f-n);
        o.m[12] = -(r+l)/(r-l);
        o.m[13] = -(t+b)/(t-b);
        o.m[14] = -(f+n)/(f-n);
        o.m[15] = 1.0f;
        return o;
    }
    static Mat4 lookAt(Vec3 eye, Vec3 center, Vec3 up){
        Vec3 f = normalize(center - eye);
        Vec3 s = normalize(cross(f, up));
        Vec3 u = cross(s, f);
        Mat4 r{};
        r.m[0]=s.x; r.m[4]=s.y; r.m[8]=s.z;   r.m[12]=-dot(s,eye);
        r.m[1]=u.x; r.m[5]=u.y; r.m[9]=u.z;   r.m[13]=-dot(u,eye);
        r.m[2]=-f.x;r.m[6]=-f.y;r.m[10]=-f.z; r.m[14]=dot(f,eye);
        r.m[3]=0;   r.m[7]=0;   r.m[11]=0;     r.m[15]=1;
        return r;
    }
    static Mat4 translate(float x, float y, float z){
        Mat4 r = identity();
        r.m[12]=x; r.m[13]=y; r.m[14]=z;
        return r;
    }
    static Mat4 rotateY(float deg){
        float rad = deg*PI/180.0f;
        float c=std::cos(rad), s=std::sin(rad);
        Mat4 r = identity();
        r.m[0]=c;  r.m[8]=s;
        r.m[2]=-s; r.m[10]=c;
        return r;
    }
    static Mat4 rotateX(float deg){
        float rad = deg*PI/180.0f;
        float c=std::cos(rad), s=std::sin(rad);
        Mat4 r = identity();
        r.m[5]=c;  r.m[9]=-s;
        r.m[6]=s;  r.m[10]=c;
        return r;
    }
    static Mat4 scale(float sx, float sy, float sz){
        Mat4 r{};
        r.m[0]=sx; r.m[5]=sy; r.m[10]=sz; r.m[15]=1;
        return r;
    }
    Mat4 operator*(const Mat4& b) const {
        Mat4 r{};
        for(int c=0;c<4;++c)
            for(int row=0;row<4;++row){
                float s=0;
                for(int k=0;k<4;++k) s += m[k*4+row] * b.m[c*4+k];
                r.m[c*4+row]=s;
            }
        return r;
    }
};

// ── Deterministic hash-based random ──────────────────────────────────────────
float rand01(int x, int y, int salt){
    uint32_t n = static_cast<uint32_t>(x*374761393u + y*668265263u + salt*2246822519u);
    n = (n ^ (n >> 13u)) * 1274126177u;
    return static_cast<float>((n ^ (n >> 16u)) & 0xffffu) / 65535.0f;
}

// ── Continuous 2D Value Noise & FBM ─────────────────────────────────────────
float noise2D(float x, float z, int salt) {
    float ix = std::floor(x);
    float iz = std::floor(z);
    float fx = x - ix;
    float fz = z - iz;
    float ux = fx * fx * (3.0f - 2.0f * fx);
    float uz = fz * fz * (3.0f - 2.0f * fz);
    int ix0 = static_cast<int>(ix);
    int iz0 = static_cast<int>(iz);
    float a = rand01(ix0,     iz0,     salt);
    float b = rand01(ix0 + 1, iz0,     salt);
    float c = rand01(ix0,     iz0 + 1, salt);
    float d = rand01(ix0 + 1, iz0 + 1, salt);
    return lerp(lerp(a, b, ux), lerp(c, d, ux), uz);
}

float fbm2D(float x, float z, int octaves, int salt) {
    float value = 0.0f;
    float amplitude = 1.0f;
    float frequency = 1.0f;
    float maxValue = 0.0f;
    for (int i = 0; i < octaves; i++) {
        value += amplitude * noise2D(x * frequency, z * frequency, salt + i * 13);
        maxValue += amplitude;
        amplitude *= 0.5f;
        frequency *= 2.0f;
    }
    return value / maxValue;
}

// ============================================================================
// SHADER SOURCES
// ============================================================================

// ── Main scene shader (Blinn-Phong + shadows + fog) ──────────────────────────
const char* VERT_MAIN = R"(
#version 330 core
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aNormal;
layout(location=2) in vec2 aUV;
layout(location=3) in vec3 aColor;

uniform mat4 uModel;
uniform mat4 uView;
uniform mat4 uProjection;
uniform mat4 uLightSpace;
uniform mat3 uNormalMat;

out vec3 vWorldPos;
out vec3 vNormal;
out vec2 vUV;
out vec3 vColor;
out vec4 vLightSpacePos;

void main(){
    vec4 wp = uModel * vec4(aPos, 1.0);
    vWorldPos = wp.xyz;
    vNormal = normalize(uNormalMat * aNormal);
    vUV = aUV;
    vColor = aColor;
    vLightSpacePos = uLightSpace * wp;
    gl_Position = uProjection * uView * wp;
}
)";

const char* FRAG_MAIN = R"(
#version 330 core
in vec3 vWorldPos;
in vec3 vNormal;
in vec2 vUV;
in vec3 vColor;
in vec4 vLightSpacePos;

uniform vec3 uCamPos;
uniform vec3 uSunDir;
uniform vec3 uSunColor;
uniform vec3 uAmbient;
uniform float uDaylight;
uniform float uTime;
uniform sampler2D uTex;
uniform sampler2D uShadow;
uniform float uEmission;
uniform float uRoughness;

#define MAX_PL 12
uniform vec3 uPLPos[MAX_PL];
uniform vec3 uPLCol[MAX_PL];
uniform int  uPLCount;

uniform vec3 uFogColor;
uniform float uFogStart;
uniform float uFogEnd;

out vec4 FragColor;

float calcShadow(vec4 lsp){
    vec3 pc = lsp.xyz / lsp.w;
    pc = pc * 0.5 + 0.5;
    if(pc.z > 1.0 || pc.x < 0.0 || pc.x > 1.0 || pc.y < 0.0 || pc.y > 1.0) return 0.0;
    float bias = max(0.005 * (1.0 - dot(normalize(vNormal), normalize(uSunDir))), 0.002);
    float shadow = 0.0;
    vec2 ts = 1.0 / textureSize(uShadow, 0);
    for(int x=-2; x<=2; x++)
        for(int y=-2; y<=2; y++){
            float d = texture(uShadow, pc.xy + vec2(x,y)*ts).r;
            shadow += pc.z - bias > d ? 1.0 : 0.0;
        }
    return shadow / 25.0;
}

void main(){
    vec3 N = normalize(vNormal);
    vec3 V = normalize(uCamPos - vWorldPos);
    vec3 albedo = texture(uTex, vUV).rgb * vColor;

    // Blinn-Phong sun
    vec3 L = normalize(uSunDir);
    float NdotL = max(dot(N, L), 0.0);
    vec3 H = normalize(L + V);
    float roughSq = uRoughness * uRoughness;
    float spec = pow(max(dot(N, H), 0.0), mix(128.0, 8.0, roughSq));

    float shadow = calcShadow(vLightSpacePos);

    vec3 diff = albedo * uSunColor * NdotL * (1.0 - shadow * 0.65);
    vec3 spc  = uSunColor * spec * mix(0.25, 0.02, roughSq) * (1.0 - shadow);
    vec3 amb  = albedo * uAmbient;

    // point lights (lanterns)
    vec3 pl = vec3(0.0);
    for(int i=0; i<uPLCount; i++){
        vec3 ld = uPLPos[i] - vWorldPos;
        float d = length(ld);
        ld /= d;
        float att = 1.0 / (1.0 + 0.14*d + 0.07*d*d);
        float pNdL = max(dot(N, ld), 0.0);
        vec3 pH = normalize(ld + V);
        float pSpec = pow(max(dot(N, pH), 0.0), 16.0) * 0.15;
        pl += (albedo * pNdL + vec3(pSpec)) * uPLCol[i] * att;
    }

    vec3 emissive = albedo * uEmission;
    vec3 color = amb + diff + spc + pl + emissive;

    // atmospheric fog
    float dist = length(uCamPos - vWorldPos);
    float fog = clamp((uFogEnd - dist) / (uFogEnd - uFogStart), 0.0, 1.0);
    color = mix(uFogColor, color, fog);

    // simple tone mapping
    color = color / (color + vec3(1.0));
    color = pow(color, vec3(1.0/2.2));

    FragColor = vec4(color, 1.0);
}
)";

// ── Shadow depth shader ──────────────────────────────────────────────────────
const char* VERT_SHADOW = R"(
#version 330 core
layout(location=0) in vec3 aPos;
uniform mat4 uModel;
uniform mat4 uLightSpace;
void main(){
    gl_Position = uLightSpace * uModel * vec4(aPos, 1.0);
}
)";
const char* FRAG_SHADOW = R"(
#version 330 core
void main(){}
)";

// ── Sky shader ───────────────────────────────────────────────────────────────
const char* VERT_SKY = R"(
#version 330 core
layout(location=0) in vec2 aPos;
out vec2 vPos;
void main(){
    vPos = aPos;
    gl_Position = vec4(aPos*2.0-1.0, 0.999, 1.0);
}
)";
const char* FRAG_SKY = R"(
#version 330 core
in vec2 vPos;
uniform float uDaylight;
uniform float uTime;
uniform vec3 uSunScreenDir;
out vec4 FragColor;

float hash(vec2 p){
    return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
}

void main(){
    // sky gradient
    vec3 dayTop = vec3(0.22, 0.45, 0.82);
    vec3 dayHor = vec3(0.82, 0.65, 0.45);
    vec3 nightTop = vec3(0.01, 0.01, 0.06);
    vec3 nightHor = vec3(0.04, 0.02, 0.05);
    // golden hour
    float golden = max(0.0, 1.0 - abs(uDaylight - 0.55) * 5.0);
    dayHor = mix(dayHor, vec3(0.95, 0.55, 0.25), golden * 0.6);
    dayTop = mix(dayTop, vec3(0.45, 0.35, 0.60), golden * 0.3);

    vec3 top = mix(nightTop, dayTop, uDaylight);
    vec3 hor = mix(nightHor, dayHor, uDaylight);
    vec3 sky = mix(hor, top, vPos.y);

    // sun disc
    float sunSize = 0.035;
    vec2 sunPos = vec2(0.5 + uSunScreenDir.x * 0.35, 0.25 + uDaylight * 0.55);
    float sunDist = length(vPos - sunPos);
    float sunGlow = exp(-sunDist * sunDist * 180.0) * uDaylight;
    float sunDisc = smoothstep(sunSize, sunSize * 0.6, sunDist) * uDaylight;
    vec3 sunColor = mix(vec3(1.0, 0.85, 0.5), vec3(1.0, 0.5, 0.2), golden);
    sky += sunColor * sunDisc * 2.0 + sunColor * sunGlow * 0.6;

    // moon
    float night = 1.0 - uDaylight;
    vec2 moonPos = vec2(0.7, 0.65);
    float moonDist = length(vPos - moonPos);
    float moonDisc = smoothstep(0.022, 0.018, moonDist) * night;
    sky += vec3(0.85, 0.88, 0.95) * moonDisc * 0.9;
    sky += vec3(0.3, 0.35, 0.5) * exp(-moonDist*moonDist*80.0) * night * 0.3;

    // stars
    if(night > 0.15){
        vec2 grid = floor(vPos * 120.0);
        float starBright = hash(grid);
        if(starBright > 0.985){
            float twinkle = 0.7 + 0.3 * sin(uTime * 3.0 + starBright * 100.0);
            vec2 starCenter = (grid + 0.5) / 120.0;
            float sd = length(vPos - starCenter) * 120.0;
            float starPoint = exp(-sd*sd*8.0) * twinkle * night;
            sky += vec3(0.9, 0.92, 1.0) * starPoint * 1.5;
        }
    }

    FragColor = vec4(sky, 1.0);
}
)";

// ── HUD shader ───────────────────────────────────────────────────────────────
const char* VERT_HUD = R"(
#version 330 core
layout(location=0) in vec2 aPos;
layout(location=1) in vec2 aUV;
layout(location=2) in vec4 aColor;
uniform mat4 uProj;
out vec2 vUV;
out vec4 vCol;
void main(){
    vUV = aUV;
    vCol = aColor;
    gl_Position = uProj * vec4(aPos, 0.0, 1.0);
}
)";
const char* FRAG_HUD = R"(
#version 330 core
in vec2 vUV;
in vec4 vCol;
uniform sampler2D uTex;
uniform int uUseTexture;
out vec4 FragColor;
void main(){
    if(uUseTexture == 1){
        float a = texture(uTex, vUV).r;
        FragColor = vec4(vCol.rgb, vCol.a * a);
    } else {
        FragColor = vCol;
    }
}
)";

// ============================================================================
// DATA STRUCTURES
// ============================================================================

struct Color { float r=1,g=1,b=1; };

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

struct Vertex {
    float pos[3];
    float normal[3];
    float uv[2];
    float color[3];
};

struct Mesh {
    GLuint vao=0, vbo=0, ebo=0;
    int vertCount=0, idxCount=0;
    void create(const std::vector<Vertex>& verts, const std::vector<uint32_t>& indices){
        vertCount = (int)verts.size();
        idxCount  = (int)indices.size();
        glGenVertexArrays(1, &vao);
        glGenBuffers(1, &vbo);
        glBindVertexArray(vao);
        glBindBuffer(GL_ARRAY_BUFFER, vbo);
        glBufferData(GL_ARRAY_BUFFER, verts.size()*sizeof(Vertex), verts.data(), GL_STATIC_DRAW);
        if(!indices.empty()){
            glGenBuffers(1, &ebo);
            glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo);
            glBufferData(GL_ELEMENT_ARRAY_BUFFER, indices.size()*sizeof(uint32_t), indices.data(), GL_STATIC_DRAW);
        }
        glEnableVertexAttribArray(0);
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(Vertex), (void*)offsetof(Vertex, pos));
        glEnableVertexAttribArray(1);
        glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, sizeof(Vertex), (void*)offsetof(Vertex, normal));
        glEnableVertexAttribArray(2);
        glVertexAttribPointer(2, 2, GL_FLOAT, GL_FALSE, sizeof(Vertex), (void*)offsetof(Vertex, uv));
        glEnableVertexAttribArray(3);
        glVertexAttribPointer(3, 3, GL_FLOAT, GL_FALSE, sizeof(Vertex), (void*)offsetof(Vertex, color));
        glBindVertexArray(0);
    }
    void draw() const {
        glBindVertexArray(vao);
        if(idxCount > 0) glDrawElements(GL_TRIANGLES, idxCount, GL_UNSIGNED_INT, nullptr);
        else glDrawArrays(GL_TRIANGLES, 0, vertCount);
        glBindVertexArray(0);
    }
    void destroy(){
        if(vao) glDeleteVertexArrays(1, &vao);
        if(vbo) glDeleteBuffers(1, &vbo);
        if(ebo) glDeleteBuffers(1, &ebo);
        vao=vbo=ebo=0;
    }
};

struct House {
    Vec3 pos, size;
    Color wall, trim;
    float yaw=0;
    bool shop=false, hasDome=false;
    int colorIdx=0;
    int floors=1;
    bool hasBalcony=false;
};

struct Minaret {
    Vec3 pos;
    Color color;
    float height;
    bool twin;
};

struct Walker {
    Vec3 base;
    float routeRadius=1, phase=0, speed=1;
    Color robe, headwrap;
    int type=0; // 0=walking, 1=standing, 2=sitting
};

struct Lantern {
    Vec3 pos;
    float phase=0;
};

struct TreeInfo {
    Vec3 pos;
    float height;
    int type; // 0=round, 1=conical, 2=palm
    float canopyRadius;
};

// Tour modes
enum TourMode { TOUR_AERIAL=0, TOUR_STREET, TOUR_GATE, TOUR_MARKET, TOUR_FREE, TOUR_COUNT };
const char* TOUR_NAMES[] = {"Aerial Overview", "Street Walk", "Gate Tour", "Market Tour", "Free Camera"};

struct App {
    HWND hwnd=nullptr;
    HDC  dc=nullptr;
    HGLRC rc=nullptr;
    int width=1280, height=720;
    bool running=true;
    bool keys[256]{};
    int  mouseX=0, mouseY=0;
    bool mouseRight=false;
    float mouseDX=0, mouseDY=0;

    TourMode tourMode = TOUR_AERIAL;
    bool cycleTime = true;
    bool showHelp = false;

    float time=0;
    float dayPhase = 0.62f; // start near golden hour
    Vec3 camera{0, 18, 55};
    float yaw=180, pitch=-18;
    float tourTime=0;

    // GL resources
    GLuint progMain=0, progShadow=0, progSky=0, progHUD=0;
    GLuint shadowFBO=0, shadowTex=0;
    int shadowSize = 2048;

    // textures
    GLuint texPlaster=0, texStone=0, texStreet=0, texWood=0;
    GLuint texRoof=0, texTextile=0, texWhite=0, texFont=0;

    // meshes
    Mesh meshTerrain, meshWalls, meshHouses, meshMinarets, meshMountains;
    Mesh meshMarket, meshTrees, meshLanterns;
    Mesh meshSkyQuad;
    Mesh meshWalkerTemplate;

    // scene data
    std::vector<Vec2> wall;
    std::vector<House> houses;
    std::vector<Minaret> minarets;
    std::vector<Walker> walkers;
    std::vector<Lantern> lamps;
    std::vector<TreeInfo> trees;

    // font
    GLuint fontVAO=0, fontVBO=0;
} g;

// ============================================================================
// TERRAIN HEIGHT
// ============================================================================
float terrainHeight(float wx, float wz){
    float dist = std::sqrt(wx*wx + wz*wz);
    float hill = std::max(0.0f, 8.0f - dist * 0.16f);
    // add smooth continuous noise
    float n1 = fbm2D(wx * 0.12f, wz * 0.12f, 3, 5) * 1.5f;
    return hill + n1;
}

float mountainHeight(float wx, float wz){
    float n = fbm2D(wx * 0.05f, wz * 0.05f, 4, 100) * 18.0f;
    float dist = std::sqrt(wx*wx + wz*wz);
    float ring = smoothstep(55.0f, 85.0f, dist); // fade in at the edge of the terrain mesh
    return n * ring;
}

// ============================================================================
// GL UTILITIES
// ============================================================================
GLuint compileShader(GLenum type, const char* src){
    GLuint s = glCreateShader(type);
    glShaderSource(s, 1, &src, nullptr);
    glCompileShader(s);
    GLint ok=0; glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    if(!ok){
        char log[1024];
        glGetShaderInfoLog(s, sizeof(log), nullptr, log);
        char msg[1200];
        snprintf(msg, sizeof(msg), "Shader compile error:\n%s", log);
        MessageBoxA(nullptr, msg, "Shader Error", MB_ICONERROR);
    }
    return s;
}

GLuint createProgram(const char* vs, const char* fs){
    GLuint v = compileShader(GL_VERTEX_SHADER, vs);
    GLuint f = compileShader(GL_FRAGMENT_SHADER, fs);
    GLuint p = glCreateProgram();
    glAttachShader(p, v);
    glAttachShader(p, f);
    glLinkProgram(p);
    GLint ok=0; glGetProgramiv(p, GL_LINK_STATUS, &ok);
    if(!ok){
        char log[1024];
        glGetProgramInfoLog(p, sizeof(log), nullptr, log);
        char msg[1200];
        snprintf(msg, sizeof(msg), "Program link error:\n%s", log);
        MessageBoxA(nullptr, msg, "Shader Error", MB_ICONERROR);
    }
    glDeleteShader(v);
    glDeleteShader(f);
    return p;
}

void setMat4(GLuint prog, const char* name, const Mat4& m){
    glUniformMatrix4fv(glGetUniformLocation(prog, name), 1, GL_FALSE, m.m);
}
void setMat3FromMat4(GLuint prog, const char* name, const Mat4& m){
    // extract upper-left 3x3
    float n[9] = { m.m[0],m.m[1],m.m[2], m.m[4],m.m[5],m.m[6], m.m[8],m.m[9],m.m[10] };
    glUniformMatrix3fv(glGetUniformLocation(prog, name), 1, GL_FALSE, n);
}
void setVec3(GLuint prog, const char* name, Vec3 v){
    glUniform3f(glGetUniformLocation(prog, name), v.x, v.y, v.z);
}
void setFloat(GLuint prog, const char* name, float v){
    glUniform1f(glGetUniformLocation(prog, name), v);
}
void setInt(GLuint prog, const char* name, int v){
    glUniform1i(glGetUniformLocation(prog, name), v);
}

// ============================================================================
// TEXTURE GENERATION
// ============================================================================
constexpr int TEX_SZ = 256;

GLuint makeTexture(Color base, Color accent, int salt, bool mortar, bool rough=false){
    std::vector<uint8_t> px(TEX_SZ*TEX_SZ*3);
    for(int y=0; y<TEX_SZ; ++y) for(int x=0; x<TEX_SZ; ++x){
        float n = rand01(x, y, salt) * 0.15f - 0.075f;
        float coarse = rand01(x/8, y/8, salt+3) * 0.10f;
        bool line = mortar && ((x%16==0) || (y%12==0));
        float mix_ = line ? 0.65f : (rough ? 0.25f*rand01(x/3,y/3,salt+9) : 0.15f*rand01(x/4,y/4,salt+9));
        float r = clampf(base.r + n + coarse + (accent.r-base.r)*mix_, 0, 1);
        float gg= clampf(base.g + n + coarse + (accent.g-base.g)*mix_, 0, 1);
        float b = clampf(base.b + n + coarse + (accent.b-base.b)*mix_, 0, 1);
        int i = (y*TEX_SZ+x)*3;
        px[i]=(uint8_t)(r*255); px[i+1]=(uint8_t)(gg*255); px[i+2]=(uint8_t)(b*255);
    }
    GLuint id;
    glGenTextures(1, &id);
    glBindTexture(GL_TEXTURE_2D, id);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, TEX_SZ, TEX_SZ, 0, GL_RGB, GL_UNSIGNED_BYTE, px.data());
    glGenerateMipmap(GL_TEXTURE_2D);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);
    return id;
}

GLuint makeWhiteTexture(){
    uint8_t px[3] = {255, 255, 255};
    GLuint id;
    glGenTextures(1, &id);
    glBindTexture(GL_TEXTURE_2D, id);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, 1, 1, 0, GL_RGB, GL_UNSIGNED_BYTE, px);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    return id;
}

void initTextures(){
    g.texPlaster = makeTexture({0.72f,0.62f,0.48f}, {0.90f,0.85f,0.72f}, 11, false);
    g.texStone   = makeTexture({0.42f,0.36f,0.30f}, {0.62f,0.55f,0.46f}, 21, true);
    g.texStreet  = makeTexture({0.40f,0.34f,0.26f}, {0.56f,0.50f,0.38f}, 31, true, true);
    g.texWood    = makeTexture({0.32f,0.18f,0.10f}, {0.54f,0.30f,0.14f}, 41, false);
    g.texRoof    = makeTexture({0.38f,0.28f,0.20f}, {0.60f,0.44f,0.30f}, 51, false, true);
    g.texTextile = makeTexture({0.65f,0.12f,0.10f}, {0.10f,0.38f,0.55f}, 61, false);
    g.texWhite   = makeWhiteTexture();
}

// ============================================================================
// FONT GENERATION — procedural bitmap font for HUD
// ============================================================================
// Minimal 5x7 pixel font covering ASCII 32-127
static const uint8_t FONT_DATA[][7] = {
    // space ! " # $ % & ' ( ) * + , - . /
    {0,0,0,0,0,0,0},{4,4,4,4,0,0,4},{10,10,0,0,0,0,0},{10,31,10,10,31,10,0},
    {4,15,20,14,5,30,4},{24,25,2,4,8,19,3},{12,18,12,21,18,13,0},{4,4,0,0,0,0,0},
    {2,4,8,8,8,4,2},{8,4,2,2,2,4,8},{0,4,21,14,21,4,0},{0,4,4,31,4,4,0},
    {0,0,0,0,0,4,8},{0,0,0,31,0,0,0},{0,0,0,0,0,0,4},{1,2,2,4,8,8,16},
    // 0-9
    {14,17,19,21,25,17,14},{4,12,4,4,4,4,14},{14,17,1,2,4,8,31},{14,17,1,6,1,17,14},
    {2,6,10,18,31,2,2},{31,16,30,1,1,17,14},{6,8,16,30,17,17,14},{31,1,2,4,4,8,8},
    {14,17,17,14,17,17,14},{14,17,17,15,1,2,12},
    // : ; < = > ? @
    {0,0,4,0,4,0,0},{0,0,4,0,4,8,0},{2,4,8,16,8,4,2},{0,0,31,0,31,0,0},
    {8,4,2,1,2,4,8},{14,17,1,2,4,0,4},{14,17,23,21,23,16,14},
    // A-Z
    {14,17,17,31,17,17,17},{30,17,17,30,17,17,30},{14,17,16,16,16,17,14},
    {30,17,17,17,17,17,30},{31,16,16,30,16,16,31},{31,16,16,30,16,16,16},
    {14,17,16,23,17,17,14},{17,17,17,31,17,17,17},{14,4,4,4,4,4,14},
    {7,2,2,2,2,18,12},{17,18,20,24,20,18,17},{16,16,16,16,16,16,31},
    {17,27,21,17,17,17,17},{17,17,25,21,19,17,17},{14,17,17,17,17,17,14},
    {30,17,17,30,16,16,16},{14,17,17,17,21,18,13},{30,17,17,30,20,18,17},
    {14,17,16,14,1,17,14},{31,4,4,4,4,4,4},{17,17,17,17,17,17,14},
    {17,17,17,17,10,10,4},{17,17,17,21,21,27,17},{17,17,10,4,10,17,17},
    {17,17,10,4,4,4,4},{31,1,2,4,8,16,31},
    // [ \ ] ^ _ `
    {14,8,8,8,8,8,14},{16,8,8,4,2,2,1},{14,2,2,2,2,2,14},{4,10,17,0,0,0,0},
    {0,0,0,0,0,0,31},{8,4,0,0,0,0,0},
    // a-z
    {0,0,14,1,15,17,15},{16,16,30,17,17,17,30},{0,0,14,17,16,17,14},
    {1,1,15,17,17,17,15},{0,0,14,17,31,16,14},{6,8,28,8,8,8,8},
    {0,0,15,17,15,1,14},{16,16,30,17,17,17,17},{4,0,12,4,4,4,14},
    {2,0,6,2,2,18,12},{16,16,18,20,24,20,18},{12,4,4,4,4,4,14},
    {0,0,26,21,21,21,21},{0,0,30,17,17,17,17},{0,0,14,17,17,17,14},
    {0,0,30,17,30,16,16},{0,0,15,17,15,1,1},{0,0,22,25,16,16,16},
    {0,0,15,16,14,1,30},{8,8,28,8,8,9,6},{0,0,17,17,17,17,15},
    {0,0,17,17,17,10,4},{0,0,17,17,21,21,10},{0,0,17,10,4,10,17},
    {0,0,17,17,15,1,14},{0,0,31,2,4,8,31},
    // { | } ~
    {6,8,8,16,8,8,6},{4,4,4,4,4,4,4},{12,2,2,1,2,2,12},{0,0,8,21,2,0,0}
};

GLuint createFontTexture(){
    const int GLYPH_W = 6, GLYPH_H = 8;
    const int COLS = 16, ROWS = 6;
    const int TW = COLS * GLYPH_W, TH = ROWS * GLYPH_H;
    std::vector<uint8_t> pixels(TW * TH, 0);

    for(int ch = 32; ch < 127; ch++){
        int idx = ch - 32;
        if(idx < 0 || idx >= 95) continue;
        int col = idx % COLS, row = idx / COLS;
        int ox = col * GLYPH_W, oy = row * GLYPH_H;
        for(int y = 0; y < 7 && y < 8; y++){
            uint8_t bits = (idx < (int)(sizeof(FONT_DATA)/sizeof(FONT_DATA[0]))) ? FONT_DATA[idx][y] : 0;
            for(int x = 0; x < 5; x++){
                if(bits & (1 << (4-x))){
                    int px_ = ox + x, py = oy + y;
                    if(px_ < TW && py < TH) pixels[py * TW + px_] = 255;
                }
            }
        }
    }

    GLuint tex;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RED, TW, TH, 0, GL_RED, GL_UNSIGNED_BYTE, pixels.data());
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    return tex;
}

// ============================================================================
// MESH BUILDERS — helper functions to build geometry
// ============================================================================
void addQuad(std::vector<Vertex>& verts, std::vector<uint32_t>& idx,
             Vec3 p0, Vec3 p1, Vec3 p2, Vec3 p3, Vec3 n,
             Vec2 uv0, Vec2 uv1, Vec2 uv2, Vec2 uv3, Color c){
    uint32_t base = (uint32_t)verts.size();
    auto V = [&](Vec3 p, Vec2 uv){
        verts.push_back({{p.x,p.y,p.z},{n.x,n.y,n.z},{uv.x,uv.y},{c.r,c.g,c.b}});
    };
    V(p0, uv0); V(p1, uv1); V(p2, uv2); V(p3, uv3);
    idx.push_back(base); idx.push_back(base+1); idx.push_back(base+2);
    idx.push_back(base); idx.push_back(base+2); idx.push_back(base+3);
}

void addBox(std::vector<Vertex>& verts, std::vector<uint32_t>& idx,
            Vec3 center, float sx, float sy, float sz, Color c, float ts=1.0f){
    float hx=sx*0.5f, hy=sy*0.5f, hz=sz*0.5f;
    Vec3 p = center;
    float u=sx*ts, v_=sy*ts, w=sz*ts;
    // front (+Z)
    addQuad(verts, idx,
        {p.x-hx,p.y-hy,p.z+hz},{p.x+hx,p.y-hy,p.z+hz},{p.x+hx,p.y+hy,p.z+hz},{p.x-hx,p.y+hy,p.z+hz},
        {0,0,1}, {0,0},{u,0},{u,v_},{0,v_}, c);
    // back (-Z)
    addQuad(verts, idx,
        {p.x+hx,p.y-hy,p.z-hz},{p.x-hx,p.y-hy,p.z-hz},{p.x-hx,p.y+hy,p.z-hz},{p.x+hx,p.y+hy,p.z-hz},
        {0,0,-1}, {0,0},{u,0},{u,v_},{0,v_}, c);
    // right (+X)
    addQuad(verts, idx,
        {p.x+hx,p.y-hy,p.z+hz},{p.x+hx,p.y-hy,p.z-hz},{p.x+hx,p.y+hy,p.z-hz},{p.x+hx,p.y+hy,p.z+hz},
        {1,0,0}, {0,0},{w,0},{w,v_},{0,v_}, c);
    // left (-X)
    addQuad(verts, idx,
        {p.x-hx,p.y-hy,p.z-hz},{p.x-hx,p.y-hy,p.z+hz},{p.x-hx,p.y+hy,p.z+hz},{p.x-hx,p.y+hy,p.z-hz},
        {-1,0,0}, {0,0},{w,0},{w,v_},{0,v_}, c);
    // top (+Y)
    addQuad(verts, idx,
        {p.x-hx,p.y+hy,p.z+hz},{p.x+hx,p.y+hy,p.z+hz},{p.x+hx,p.y+hy,p.z-hz},{p.x-hx,p.y+hy,p.z-hz},
        {0,1,0}, {0,0},{u,0},{u,w},{0,w}, c);
    // bottom (-Y)
    addQuad(verts, idx,
        {p.x-hx,p.y-hy,p.z-hz},{p.x+hx,p.y-hy,p.z-hz},{p.x+hx,p.y-hy,p.z+hz},{p.x-hx,p.y-hy,p.z+hz},
        {0,-1,0}, {0,0},{u,0},{u,w},{0,w}, c);
}

void addCylinder(std::vector<Vertex>& verts, std::vector<uint32_t>& idx,
                 Vec3 base, float r, float h, int sides, Color c, float ts=1.0f){
    uint32_t bv = (uint32_t)verts.size();
    // sides
    for(int i=0; i<=sides; i++){
        float a = i * TAU / sides;
        float cx = std::cos(a), cz = std::sin(a);
        float u = (float)i / sides * ts;
        Vec3 n{cx, 0, cz};
        verts.push_back({{base.x+cx*r, base.y, base.z+cz*r}, {n.x,n.y,n.z}, {u,0}, {c.r,c.g,c.b}});
        verts.push_back({{base.x+cx*r, base.y+h, base.z+cz*r}, {n.x,n.y,n.z}, {u,h*ts}, {c.r,c.g,c.b}});
    }
    for(int i=0; i<sides; i++){
        uint32_t b2 = bv + i*2;
        idx.push_back(b2); idx.push_back(b2+1); idx.push_back(b2+3);
        idx.push_back(b2); idx.push_back(b2+3); idx.push_back(b2+2);
    }
    // top cap
    uint32_t topCenter = (uint32_t)verts.size();
    verts.push_back({{base.x, base.y+h, base.z}, {0,1,0}, {0.5f,0.5f}, {c.r,c.g,c.b}});
    for(int i=0; i<=sides; i++){
        float a = i * TAU / sides;
        float cx = std::cos(a), cz = std::sin(a);
        verts.push_back({{base.x+cx*r, base.y+h, base.z+cz*r}, {0,1,0},
            {cx*0.5f+0.5f, cz*0.5f+0.5f}, {c.r,c.g,c.b}});
    }
    for(int i=0; i<sides; i++){
        idx.push_back(topCenter);
        idx.push_back(topCenter+1+i);
        idx.push_back(topCenter+2+i);
    }
}

void addDome(std::vector<Vertex>& verts, std::vector<uint32_t>& idx,
             Vec3 base, float r, int stacks, int slices, Color c){
    uint32_t bv = (uint32_t)verts.size();
    for(int i=0; i<=stacks; i++){
        float phi = i * (PI*0.5f) / stacks;
        for(int j=0; j<=slices; j++){
            float theta = j * TAU / slices;
            float x = std::cos(theta)*std::cos(phi)*r;
            float y = std::sin(phi)*r;
            float z = std::sin(theta)*std::cos(phi)*r;
            Vec3 n = normalize({x,y,z});
            float u = (float)j/slices, v_ = (float)i/stacks;
            verts.push_back({{base.x+x,base.y+y,base.z+z},{n.x,n.y,n.z},{u,v_},{c.r,c.g,c.b}});
        }
    }
    for(int i=0; i<stacks; i++){
        for(int j=0; j<slices; j++){
            uint32_t a = bv + i*(slices+1)+j;
            uint32_t b = a + slices+1;
            idx.push_back(a); idx.push_back(b); idx.push_back(b+1);
            idx.push_back(a); idx.push_back(b+1); idx.push_back(a+1);
        }
    }
}

void addCone(std::vector<Vertex>& verts, std::vector<uint32_t>& idx,
             Vec3 base, float r, float h, int sides, Color c){
    uint32_t tipIdx = (uint32_t)verts.size();
    verts.push_back({{base.x, base.y+h, base.z}, {0,1,0}, {0.5f,1}, {c.r,c.g,c.b}});
    for(int i=0; i<=sides; i++){
        float a = i * TAU / sides;
        float cx = std::cos(a), cz = std::sin(a);
        float ny = r / std::sqrt(r*r+h*h);
        float nxz = h / std::sqrt(r*r+h*h);
        Vec3 n = normalize({cx*nxz, ny, cz*nxz});
        verts.push_back({{base.x+cx*r, base.y, base.z+cz*r}, {n.x,n.y,n.z},
            {(float)i/sides, 0}, {c.r,c.g,c.b}});
    }
    for(int i=0; i<sides; i++){
        idx.push_back(tipIdx);
        idx.push_back(tipIdx+1+i);
        idx.push_back(tipIdx+2+i);
    }
}

void buildMountains(Mesh& mesh){
    std::vector<Vertex> verts;
    std::vector<uint32_t> idx;

    int radSteps = 96;
    int distSteps = 16;
    float rMin = 135.0f;
    float rMax = 320.0f;

    auto getMountainHeight = [](float x, float z) -> float {
        float dist = std::sqrt(x*x + z*z);
        // fade height near edges
        float weight = smoothstep(135.0f, 180.0f, dist) * smoothstep(320.0f, 250.0f, dist);
        // multi-octave FBM for rugged peaks
        float h = fbm2D(x * 0.012f, z * 0.012f, 5, 200) * 52.0f;
        // base height offset for mountain range silhouette
        return h * weight - 2.0f;
    };

    for(int d=0; d<=distSteps; d++){
        float t = (float)d / distSteps;
        float r = rMin + t * (rMax - rMin);

        for(int s=0; s<=radSteps; s++){
            float theta = (float)s / radSteps * TAU;
            float x = r * std::cos(theta);
            float z = r * std::sin(theta);
            float y = getMountainHeight(x, z);

            // normal estimation
            float delta = 0.8f;
            float nx = getMountainHeight(x-delta, z) - getMountainHeight(x+delta, z);
            float nz = getMountainHeight(x, z-delta) - getMountainHeight(x, z+delta);
            Vec3 n = normalize({nx, 2.0f*delta, nz});

            // Color gradient: dark green at base, brown/grey peaks, white tips
            Color c;
            float hFactor = y / 50.0f;
            if(hFactor < 0.25f){
                // Dark green/brown base
                c = {0.15f, 0.22f, 0.12f};
            } else if(hFactor < 0.65f){
                // Slate grey/rocky
                float w = (hFactor - 0.25f) / 0.4f;
                c = {lerp(0.15f, 0.38f, w), lerp(0.22f, 0.36f, w), lerp(0.12f, 0.35f, w)};
            } else {
                // Snowy peaks
                float w = (hFactor - 0.65f) / 0.35f;
                c = {lerp(0.38f, 0.82f, w), lerp(0.36f, 0.82f, w), lerp(0.35f, 0.85f, w)};
            }

            float ts = 0.03f;
            verts.push_back({{x, y, z}, {n.x, n.y, n.z}, {x*ts, z*ts}, {c.r, c.g, c.b}});
        }
    }

    for(int d=0; d<distSteps; d++){
        for(int s=0; s<radSteps; s++){
            uint32_t tl = d * (radSteps + 1) + s;
            uint32_t tr = tl + 1;
            uint32_t bl = tl + radSteps + 1;
            uint32_t br = bl + 1;

            idx.push_back(tl); idx.push_back(bl); idx.push_back(tr);
            idx.push_back(tr); idx.push_back(bl); idx.push_back(br);
        }
    }

    mesh.create(verts, idx);
}

void buildTerrain(Mesh& mesh){
    std::vector<Vertex> verts;
    std::vector<uint32_t> idx;

    int steps = 80;
    float range = 100.0f;
    float step = range * 2.0f / steps;

    auto getHeight = [](float x, float z) -> float {
        return terrainHeight(x, z) + mountainHeight(x, z);
    };

    // generate vertices
    for(int row=0; row<=steps; row++){
        for(int col=0; col<=steps; col++){
            float x = -range + col * step;
            float z = -range + row * step;
            float y = getHeight(x, z);

            // compute normal via finite differences
            float dx = 0.5f;
            float nx = getHeight(x-dx,z) - getHeight(x+dx,z);
            float nz = getHeight(x,z-dx) - getHeight(x,z+dx);
            Vec3 n = normalize({nx, 2.0f*dx, nz});

            float dist = std::sqrt(x*x+z*z);
            // color by type: green outside, brown streets inside
            Color c;
            if(dist > 52.0f){
                float gv = 0.25f + rand01((int)(x*0.2f),(int)(z*0.2f),80)*0.15f;
                c = {gv*0.7f, gv, gv*0.4f}; // green terrain
            } else {
                c = {0.52f, 0.44f, 0.34f}; // city ground
            }

            float ts = 0.12f;
            verts.push_back({{x,y,z},{n.x,n.y,n.z},{x*ts,z*ts},{c.r,c.g,c.b}});
        }
    }

    // indices
    for(int row=0; row<steps; row++){
        for(int col=0; col<steps; col++){
            uint32_t tl = row*(steps+1)+col;
            uint32_t tr = tl+1;
            uint32_t bl = tl+steps+1;
            uint32_t br = bl+1;
            idx.push_back(tl); idx.push_back(bl); idx.push_back(tr);
            idx.push_back(tr); idx.push_back(bl); idx.push_back(br);
        }
    }

    mesh.create(verts, idx);
}

void buildWalls(Mesh& mesh){
    std::vector<Vertex> verts;
    std::vector<uint32_t> idx;

    for(size_t i=0; i<g.wall.size(); i++){
        Vec2 a = g.wall[i];
        Vec2 b = g.wall[(i+1)%g.wall.size()];
        float dx = b.x-a.x, dz = b.y-a.y;
        float len = std::sqrt(dx*dx+dz*dz);
        float nx = -dz/len, nz = dx/len; // outward normal

        float wallH = 5.6f, wallW = 3.0f;
        int segs = (int)(len / 3.0f);
        if(segs<1) segs=1;

        for(int s=0; s<segs; s++){
            float t0 = (float)s/segs, t1 = (float)(s+1)/segs;
            float x0 = a.x+dx*t0, z0 = a.y+dz*t0;
            float x1 = a.x+dx*t1, z1 = a.y+dz*t1;
            float y0 = terrainHeight(x0,z0);
            float y1 = terrainHeight(x1,z1);
            float yBase = std::min(y0, y1) - 0.5f;

            Color wc = {0.52f, 0.46f, 0.38f};

            // outer face
            addQuad(verts, idx,
                {x0, yBase, z0}, {x1, yBase, z1},
                {x1, yBase+wallH, z1}, {x0, yBase+wallH, z0},
                {nx, 0, nz},
                {0,0},{len/segs*0.15f,0},{len/segs*0.15f,wallH*0.15f},{0,wallH*0.15f}, wc);

            // inner face
            addQuad(verts, idx,
                {x1, yBase, z1}, {x0, yBase, z0},
                {x0, yBase+wallH, z0}, {x1, yBase+wallH, z1},
                {-nx, 0, -nz},
                {0,0},{len/segs*0.15f,0},{len/segs*0.15f,wallH*0.15f},{0,wallH*0.15f}, wc);

            // top
            addQuad(verts, idx,
                {x0, yBase+wallH, z0}, {x1, yBase+wallH, z1},
                {x1+nx*wallW*0.05f, yBase+wallH, z1+nz*wallW*0.05f},
                {x0+nx*wallW*0.05f, yBase+wallH, z0+nz*wallW*0.05f},
                {0,1,0},
                {0,0},{1,0},{1,1},{0,1}, {wc.r*0.85f,wc.g*0.85f,wc.b*0.85f});

            // crenellations
            float segLen = len/segs;
            int cren = std::max(1, (int)(segLen / 2.8f));
            for(int c=0; c<cren; c++){
                float ct = (c + 0.5f) / cren;
                float cx = x0 + (x1-x0)*ct;
                float cz = z0 + (z1-z0)*ct;
                float cy = yBase + wallH;
                addBox(verts, idx, {cx+nx*0.1f, cy+0.5f, cz+nz*0.1f}, 1.2f, 1.0f, 1.2f,
                       {wc.r*0.8f, wc.g*0.8f, wc.b*0.8f}, 0.2f);
            }
        }
    }

    // 5 Gates
    int gateIdx[] = {0, 2, 4, 6, 8};
    for(int k=0; k<5; k++){
        int gi = gateIdx[k];
        Vec2 a = g.wall[gi];
        Vec2 b = g.wall[(gi+1)%g.wall.size()];
        float mx = (a.x+b.x)*0.5f, mz = (a.y+b.y)*0.5f;
        float ty = terrainHeight(mx, mz);

        Color gc = {0.46f, 0.38f, 0.30f};

        // gate towers (flanking)
        float dx = b.x-a.x, dz_ = b.y-a.y;
        float len = std::sqrt(dx*dx+dz_*dz_);
        float perpX = -dz_/len, perpZ = dx/len;

        // main gate structure
        addBox(verts, idx, {mx, ty+4.0f, mz}, 4.5f, 8.0f, 4.5f, gc, 0.15f);

        // tower left
        addBox(verts, idx, {mx+dx*0.15f, ty+4.5f, mz+dz_*0.15f}, 3.0f, 9.0f, 3.0f,
               {gc.r*0.9f, gc.g*0.9f, gc.b*0.9f}, 0.14f);
        // tower right
        addBox(verts, idx, {mx-dx*0.15f, ty+4.5f, mz-dz_*0.15f}, 3.0f, 9.0f, 3.0f,
               {gc.r*0.9f, gc.g*0.9f, gc.b*0.9f}, 0.14f);

        // arch (as a lighter colored band)
        addBox(verts, idx, {mx+perpX*2.3f, ty+5.8f, mz+perpZ*2.3f}, 3.8f, 1.0f, 0.5f,
               {gc.r*0.75f, gc.g*0.75f, gc.b*0.75f}, 0.15f);

        // wooden doors
        addBox(verts, idx, {mx+perpX*2.35f, ty+2.0f, mz+perpZ*2.35f}, 3.2f, 4.0f, 0.3f,
               {0.22f, 0.12f, 0.06f}, 0.3f);
    }

    mesh.create(verts, idx);
}

void buildHouses(Mesh& mesh){
    std::vector<Vertex> verts;
    std::vector<uint32_t> idx;

    for(const House& h : g.houses){
        Vec3 p = h.pos;
        float sx=h.size.x, sy=h.size.y, sz=h.size.z;

        // main body
        addBox(verts, idx, {p.x, p.y+sy*0.5f, p.z}, sx, sy, sz, h.wall, 0.4f);

        // flat roof with slight lip
        Color roofC = {h.wall.r*0.7f, h.wall.g*0.7f, h.wall.b*0.7f};
        addBox(verts, idx, {p.x, p.y+sy+0.15f, p.z}, sx+0.3f, 0.28f, sz+0.3f, roofC, 0.3f);

        // parapet (low walls on roof)
        float pw = 0.18f, ph = 0.45f;
        addBox(verts, idx, {p.x, p.y+sy+0.28f+ph*0.5f, p.z+sz*0.5f+0.15f}, sx+0.3f, ph, pw, h.wall, 0.2f);
        addBox(verts, idx, {p.x, p.y+sy+0.28f+ph*0.5f, p.z-sz*0.5f-0.15f}, sx+0.3f, ph, pw, h.wall, 0.2f);
        addBox(verts, idx, {p.x+sx*0.5f+0.15f, p.y+sy+0.28f+ph*0.5f, p.z}, pw, ph, sz+0.3f, h.wall, 0.2f);
        addBox(verts, idx, {p.x-sx*0.5f-0.15f, p.y+sy+0.28f+ph*0.5f, p.z}, pw, ph, sz+0.3f, h.wall, 0.2f);

        // dome on some houses
        if(h.hasDome){
            float dr = std::min(sx, sz) * 0.32f;
            addDome(verts, idx, {p.x, p.y+sy+0.28f, p.z}, dr, 5, 12, h.wall);
        }

        // second floor for multi-story
        if(h.floors >= 2){
            float f2y = sy * 0.55f;
            // trim band between floors
            addBox(verts, idx, {p.x, p.y+f2y, p.z+sz*0.5f+0.03f}, sx+0.06f, 0.18f, 0.08f, h.trim, 0.2f);
            addBox(verts, idx, {p.x, p.y+f2y, p.z-sz*0.5f-0.03f}, sx+0.06f, 0.18f, 0.08f, h.trim, 0.2f);
        }

        // balcony
        if(h.hasBalcony){
            float bY = p.y + sy * 0.6f;
            // balcony platform
            addBox(verts, idx, {p.x, bY, p.z+sz*0.5f+0.45f}, sx*0.6f, 0.12f, 0.9f,
                   {0.28f,0.16f,0.08f}, 0.3f);
            // balcony railing
            addBox(verts, idx, {p.x, bY+0.35f, p.z+sz*0.5f+0.88f}, sx*0.6f, 0.08f, 0.06f,
                   {0.25f,0.14f,0.07f}, 0.3f);
            // support brackets
            for(int br=-1; br<=1; br+=2){
                addBox(verts, idx, {p.x+br*sx*0.25f, bY-0.2f, p.z+sz*0.5f+0.3f},
                       0.1f, 0.4f, 0.6f, {0.25f,0.14f,0.07f}, 0.3f);
            }
        }

        // colored trim band
        addBox(verts, idx, {p.x, p.y+sy*0.22f, p.z+sz*0.5f+0.03f},
               sx+0.06f, 0.20f, 0.08f, h.trim, 0.2f);

        // door
        addBox(verts, idx, {p.x, p.y+0.9f, p.z+sz*0.5f+0.04f},
               1.1f, 1.8f, 0.12f, {0.22f,0.12f,0.05f}, 0.4f);
        // door arch
        addBox(verts, idx, {p.x, p.y+1.85f, p.z+sz*0.5f+0.05f},
               1.1f, 0.3f, 0.10f, h.trim, 0.2f);

        // windows (2 per face)
        for(int w=-1; w<=1; w+=2){
            // window recess (dark)
            addBox(verts, idx, {p.x+w*sx*0.28f, p.y+sy*0.55f, p.z+sz*0.5f+0.04f},
                   0.60f, 0.60f, 0.08f, {0.12f,0.20f,0.35f}, 0.2f);
            // window frame (trim color)
            addBox(verts, idx, {p.x+w*sx*0.28f, p.y+sy*0.55f, p.z+sz*0.5f+0.06f},
                   0.72f, 0.72f, 0.04f, h.trim, 0.2f);
        }

        // shop awning
        if(h.shop){
            Color awning = HARARI_COLORS[(h.colorIdx*3+2)%NUM_COLORS];
            addBox(verts, idx, {p.x, p.y+0.5f, p.z+sz*0.5f+0.45f},
                   sx*0.85f, 0.06f, 0.85f, awning, 0.5f);
            // support poles
            for(int sp=-1; sp<=1; sp+=2){
                addBox(verts, idx, {p.x+sp*sx*0.35f, p.y+0.25f, p.z+sz*0.5f+0.8f},
                       0.08f, 0.7f, 0.08f, {0.28f,0.18f,0.08f}, 0.3f);
            }
        }
    }

    mesh.create(verts, idx);
}

void buildMinarets(Mesh& mesh){
    std::vector<Vertex> verts;
    std::vector<uint32_t> idx;

    for(const Minaret& m : g.minarets){
        if(m.twin){
            float sep = 2.5f;
            for(int s=-1; s<=1; s+=2){
                Vec3 bp = {m.pos.x+s*sep, m.pos.y, m.pos.z};
                // main shaft
                addCylinder(verts, idx, bp, 0.85f, m.height, 16, m.color, 0.4f);
                // balcony ring
                Color bc = {m.color.r*0.8f, m.color.g*0.8f, m.color.b*0.8f};
                addCylinder(verts, idx, {bp.x,bp.y+m.height*0.7f,bp.z}, 1.15f, 0.3f, 16, bc, 0.3f);
                // upper shaft
                addCylinder(verts, idx, {bp.x,bp.y+m.height*0.72f,bp.z}, 0.60f, m.height*0.25f, 16, m.color, 0.4f);
                // pointed top
                addCone(verts, idx, {bp.x,bp.y+m.height*0.97f,bp.z}, 0.60f, 1.8f, 16, m.color);
                // finial
                addCylinder(verts, idx, {bp.x,bp.y+m.height*0.97f+1.8f,bp.z}, 0.10f, 0.5f, 8, m.color, 0.5f);
            }
            // connecting base
            addBox(verts, idx, {m.pos.x,m.pos.y+m.height*0.12f,m.pos.z},
                   sep*2+1.7f, m.height*0.24f, 2.8f, m.color, 0.2f);
            // mosque body
            addBox(verts, idx, {m.pos.x,m.pos.y+2.5f,m.pos.z-2.0f},
                   6.0f, 5.0f, 4.0f, {m.color.r*0.9f,m.color.g*0.9f,m.color.b*0.9f}, 0.2f);
            addDome(verts, idx, {m.pos.x,m.pos.y+5.0f,m.pos.z-2.0f},
                    2.5f, 6, 16, m.color);
        } else {
            // single minaret
            addCylinder(verts, idx, m.pos, 0.75f, m.height, 16, m.color, 0.4f);
            Color bc = {m.color.r*0.75f, m.color.g*0.75f, m.color.b*0.75f};
            addCylinder(verts, idx, {m.pos.x,m.pos.y+m.height*0.65f,m.pos.z}, 1.05f, 0.28f, 16, bc, 0.3f);
            addCylinder(verts, idx, {m.pos.x,m.pos.y+m.height*0.67f,m.pos.z}, 0.52f, m.height*0.28f, 16, m.color, 0.4f);
            addCone(verts, idx, {m.pos.x,m.pos.y+m.height*0.95f,m.pos.z}, 0.52f, 1.5f, 16, m.color);
            // mosque base
            addBox(verts, idx, {m.pos.x+1.5f,m.pos.y+2.0f,m.pos.z},
                   4.0f, 4.0f, 3.5f, {m.color.r*0.85f,m.color.g*0.85f,m.color.b*0.85f}, 0.2f);
            addDome(verts, idx, {m.pos.x+1.5f,m.pos.y+4.0f,m.pos.z},
                    1.5f, 5, 12, m.color);
        }
    }

    mesh.create(verts, idx);
}

void buildMarket(Mesh& mesh){
    std::vector<Vertex> verts;
    std::vector<uint32_t> idx;

    for(int i=0; i<16; i++){
        float a = i * TAU / 16.0f;
        float r = 5.5f + (i%2)*2.5f;
        float px = std::cos(a)*r, pz = std::sin(a)*r;
        float ty = terrainHeight(px, pz);

        Color stall = {0.32f,0.18f,0.09f};
        Color goods = HARARI_COLORS[i%NUM_COLORS];
        Color awning = HARARI_COLORS[(i+4)%NUM_COLORS];

        // table
        addBox(verts, idx, {px, ty+0.55f, pz}, 2.6f, 0.5f, 1.4f, stall, 0.4f);
        // legs
        for(int lx=-1;lx<=1;lx+=2) for(int lz=-1;lz<=1;lz+=2)
            addBox(verts, idx, {px+lx*1.0f, ty+0.15f, pz+lz*0.5f}, 0.1f, 0.4f, 0.1f, stall, 0.3f);
        // goods
        addBox(verts, idx, {px, ty+0.95f, pz}, 2.0f, 0.25f, 0.9f, goods, 0.6f);
        // awning
        addBox(verts, idx, {px, ty+1.75f, pz}, 2.8f, 0.06f, 1.5f, awning, 0.5f);
        // awning poles
        for(int sp=-1; sp<=1; sp+=2)
            addBox(verts, idx, {px+sp*1.1f, ty+1.0f, pz+0.6f}, 0.08f, 1.5f, 0.08f, stall, 0.3f);
    }

    // center fountain
    float ty = terrainHeight(0, 0);
    addCylinder(verts, idx, {0, ty, 0}, 1.8f, 0.6f, 20, {0.45f,0.38f,0.32f}, 0.3f);
    // water surface
    addCylinder(verts, idx, {0, ty+0.55f, 0}, 1.5f, 0.08f, 20, {0.30f,0.48f,0.62f}, 0.3f);
    // fountain pillar
    addCylinder(verts, idx, {0, ty+0.6f, 0}, 0.25f, 1.2f, 12, {0.5f,0.42f,0.36f}, 0.3f);
    addDome(verts, idx, {0, ty+1.8f, 0}, 0.4f, 4, 10, {0.5f,0.42f,0.36f});

    mesh.create(verts, idx);
}

void buildTrees(Mesh& mesh){
    std::vector<Vertex> verts;
    std::vector<uint32_t> idx;

    for(const TreeInfo& t : g.trees){
        Color trunk = {0.30f+rand01((int)t.pos.x,0,50)*0.1f, 0.18f, 0.08f};
        Color leaf;
        float gv = 0.3f + rand01((int)t.pos.x,(int)t.pos.z,51)*0.25f;
        leaf = {gv*0.5f, gv, gv*0.3f};

        // trunk
        addCylinder(verts, idx, t.pos, 0.15f+t.canopyRadius*0.08f, t.height*0.6f, 8, trunk, 0.4f);

        Vec3 canopyBase = {t.pos.x, t.pos.y+t.height*0.5f, t.pos.z};

        if(t.type == 0){
            // round tree — sphere approximation as stacked cylinders
            int layers = 4;
            for(int l=0; l<layers; l++){
                float lf = (float)l/layers;
                float r = t.canopyRadius * std::cos(lf*PI*0.5f - PI*0.15f);
                float y = canopyBase.y + lf*t.height*0.45f;
                float h = t.height*0.45f/layers;
                Color lc = {leaf.r*(1.0f-lf*0.15f), leaf.g*(1.0f-lf*0.1f), leaf.b*(1.0f-lf*0.15f)};
                addCylinder(verts, idx, {canopyBase.x, y, canopyBase.z}, r, h, 10, lc, 0.3f);
            }
        } else if(t.type == 1){
            // conical tree
            addCone(verts, idx, canopyBase, t.canopyRadius, t.height*0.55f, 10, leaf);
        } else {
            // palm tree — taller thinner trunk, frond suggestion at top
            float frondH = t.height*0.15f;
            for(int f=0; f<6; f++){
                float fa = f * TAU / 6.0f;
                float fx = std::cos(fa)*t.canopyRadius*0.6f;
                float fz = std::sin(fa)*t.canopyRadius*0.6f;
                Vec3 fb = {canopyBase.x, canopyBase.y+t.height*0.35f, canopyBase.z};
                // simplified frond as thin box
                addBox(verts, idx, {fb.x+fx, fb.y, fb.z+fz},
                       0.15f, 0.06f, t.canopyRadius*1.2f,
                       {leaf.r*0.9f, leaf.g*0.95f, leaf.b*0.85f}, 0.3f);
            }
            // crown top
            addDome(verts, idx, {canopyBase.x, canopyBase.y+t.height*0.32f, canopyBase.z},
                    t.canopyRadius*0.5f, 3, 8, leaf);
        }
    }

    mesh.create(verts, idx);
}

void buildWalkerTemplate(Mesh& mesh){
    // Build a simple humanoid at origin facing +Z, standing at y=0
    std::vector<Vertex> verts;
    std::vector<uint32_t> idx;
    Color skin = {0.55f, 0.38f, 0.25f};
    Color robe = {1.0f, 1.0f, 1.0f}; // will be colored via uniform/vColor
    Color head = {0.9f, 0.9f, 0.85f};

    // body (robe)
    addBox(verts, idx, {0, 1.1f, 0}, 0.48f, 1.3f, 0.36f, robe, 0.2f);
    // head
    addBox(verts, idx, {0, 2.0f, 0}, 0.30f, 0.30f, 0.30f, skin, 0.2f);
    // headwrap
    addCylinder(verts, idx, {0, 2.10f, 0}, 0.19f, 0.22f, 10, head, 0.3f);
    // legs
    addBox(verts, idx, {-0.12f, 0.38f, 0}, 0.13f, 0.7f, 0.13f, {0.3f,0.22f,0.15f}, 0.2f);
    addBox(verts, idx, { 0.12f, 0.38f, 0}, 0.13f, 0.7f, 0.13f, {0.3f,0.22f,0.15f}, 0.2f);
    // arms
    addBox(verts, idx, {-0.30f, 1.3f, 0}, 0.12f, 0.65f, 0.12f, robe, 0.2f);
    addBox(verts, idx, { 0.30f, 1.3f, 0}, 0.12f, 0.65f, 0.12f, robe, 0.2f);

    mesh.create(verts, idx);
}

void buildLanterns(Mesh& mesh){
    std::vector<Vertex> verts;
    std::vector<uint32_t> idx;

    for(const Lantern& l : g.lamps){
        Color pole = {0.15f, 0.12f, 0.08f};
        Color lamp = {1.0f, 0.65f, 0.25f};

        // pole
        addBox(verts, idx, {l.pos.x, l.pos.y-0.5f, l.pos.z}, 0.10f, 2.6f, 0.10f, pole, 0.3f);
        // lamp housing
        addCylinder(verts, idx, {l.pos.x, l.pos.y+0.6f, l.pos.z}, 0.22f, 0.45f, 10, lamp, 0.3f);
        // top cap
        addCone(verts, idx, {l.pos.x, l.pos.y+1.05f, l.pos.z}, 0.28f, 0.20f, 10, pole);
    }

    mesh.create(verts, idx);
}

void buildSkyQuad(Mesh& mesh){
    std::vector<Vertex> verts;
    std::vector<uint32_t> idx;
    // fullscreen quad (0,0)-(1,1)
    verts.push_back({{0,0,0},{0,0,1},{0,0},{1,1,1}});
    verts.push_back({{1,0,0},{0,0,1},{1,0},{1,1,1}});
    verts.push_back({{1,1,0},{0,0,1},{1,1},{1,1,1}});
    verts.push_back({{0,1,0},{0,0,1},{0,1},{1,1,1}});
    idx = {0,1,2, 0,2,3};
    mesh.create(verts, idx);
}

// ============================================================================
// SCENE INITIALIZATION
// ============================================================================
void initScene(){
    // Jugol wall — elliptical perimeter
    g.wall = {
        {-44,-30},{-26,-48},{8,-46},{34,-32},{48,-8},
        {42,20},{18,42},{-14,46},{-40,28},{-54,-2}
    };

    // Dense organic housing
    for(int row=-10; row<=10; row++){
        for(int col=-10; col<=10; col++){
            float jx = (rand01(col,row,1)-0.5f)*3.5f;
            float jz = (rand01(col,row,2)-0.5f)*3.2f;
            float px = col*5.4f+jx, pz = row*5.2f+jz;

            float dist = std::sqrt(px*px + pz*pz);
            if(dist > 44.0f) continue;
            if(std::abs(px)<4.5f && std::abs(pz)<4.0f) continue; // plaza
            if(std::abs(px)<2.2f && dist<35.0f) continue; // N-S street
            if(std::abs(pz)<1.8f && dist<30.0f) continue; // E-W street

            float ty = terrainHeight(px, pz);
            float sx = 2.8f + rand01(col,row,3)*2.4f;
            float sz = 2.6f + rand01(col,row,4)*2.2f;
            float sy = 2.5f + rand01(col,row,5)*3.2f;

            int ci = (int)(rand01(col,row,6)*NUM_COLORS) % NUM_COLORS;
            int ti = (ci+2+(int)(rand01(col,row,8)*4)) % NUM_COLORS;
            bool shop = rand01(col,row,7) > 0.72f;
            bool dome = rand01(col,row,9) > 0.92f;
            int floors = rand01(col,row,10) > 0.60f ? 2 : 1;
            bool balcony = floors >= 2 && rand01(col,row,11) > 0.50f;

            g.houses.push_back({{px,ty,pz},{sx,sy,sz},
                HARARI_COLORS[ci], HARARI_COLORS[ti],
                rand01(col,row,12)*360.0f, shop, dome, ci, floors, balcony});
        }
    }

    // Minarets
    g.minarets.push_back({{-8.0f, terrainHeight(-8,5), 5.0f}, {0.22f,0.68f,0.28f}, 12.0f, false});
    g.minarets.push_back({{10.0f, terrainHeight(10,8), 8.0f}, {0.92f,0.78f,0.15f}, 14.0f, true});
    g.minarets.push_back({{-18.0f, terrainHeight(-18,-5), -5.0f}, {0.85f,0.85f,0.80f}, 10.0f, false});
    g.minarets.push_back({{22.0f, terrainHeight(22,-12), -12.0f}, {0.75f,0.65f,0.45f}, 11.0f, false});

    // Walkers
    for(int i=0; i<48; i++){
        float a = i * TAU / 48.0f;
        float r = 3.0f + rand01(i,0,15)*32.0f;
        Color robe = HARARI_COLORS[(int)(rand01(i,1,20)*NUM_COLORS)%NUM_COLORS];
        Color head = {0.95f,0.92f,0.85f};
        if(rand01(i,2,21)>0.5f) head = {0.08f,0.08f,0.08f};
        int type = 0;
        if(i < 6) type = 1; // standing
        else if(i < 10) type = 2; // sitting
        g.walkers.push_back({
            {std::cos(a)*r, 0, std::sin(a)*r},
            1.5f + rand01(i,3,22)*4.0f,
            rand01(i,4,23)*TAU,
            0.25f + rand01(i,5,24)*0.5f,
            robe, head, type
        });
    }

    // Lanterns
    for(int i=0; i<42; i++){
        float a = i * TAU / 42.0f;
        float r = (i%4==0) ? 36.0f : (5.0f + (float)(i%9)*3.5f);
        float px = std::cos(a)*r, pz = std::sin(a)*r;
        g.lamps.push_back({{px, terrainHeight(px,pz)+2.6f, pz}, rand01(i,0,30)*6.0f});
    }

    // Trees — inside and outside the wall
    for(int i=0; i<200; i++){
        float a = rand01(i, 0, 40) * TAU;
        float r;
        if(i < 60) {
            // outside wall — scattered in the green area
            r = 50.0f + rand01(i, 1, 41) * 40.0f;
        } else if(i < 120) {
            // near wall
            r = 42.0f + rand01(i, 1, 41) * 12.0f;
        } else {
            // inside city — sparse
            r = 5.0f + rand01(i, 1, 41) * 35.0f;
            // skip if too close to center
            if(r < 8.0f) continue;
        }
        float px = std::cos(a)*r, pz = std::sin(a)*r;
        float ty = terrainHeight(px, pz);

        int type;
        if(i < 40) type = 2; // palms
        else if(rand01(i,2,42) > 0.6f) type = 1; // conical
        else type = 0; // round

        float h = 3.0f + rand01(i,3,43)*5.0f;
        float cr = 1.0f + rand01(i,4,44)*2.0f;

        g.trees.push_back({{px, ty, pz}, h, type, cr});
    }
}

// ============================================================================
// SHADOW MAP SETUP
// ============================================================================
void initShadowMap(){
    glGenFramebuffers(1, &g.shadowFBO);
    glGenTextures(1, &g.shadowTex);
    glBindTexture(GL_TEXTURE_2D, g.shadowTex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT24, g.shadowSize, g.shadowSize, 0,
                 GL_DEPTH_COMPONENT, GL_FLOAT, nullptr);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_BORDER);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_BORDER);
    float borderColor[] = {1,1,1,1};
    glTexParameterfv(GL_TEXTURE_2D, GL_TEXTURE_BORDER_COLOR, borderColor);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_COMPARE_MODE, GL_NONE);

    glBindFramebuffer(GL_FRAMEBUFFER, g.shadowFBO);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, g.shadowTex, 0);
    glDrawBuffer(GL_NONE);
    glReadBuffer(GL_NONE);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
}

// ============================================================================
// RENDERING
// ============================================================================

void drawMeshWithTex(const Mesh& mesh, GLuint tex, GLuint prog, const Mat4& model,
                     float emission=0.0f, float roughness=0.75f){
    glUseProgram(prog);
    setMat4(prog, "uModel", model);
    setMat3FromMat4(prog, "uNormalMat", model); // approximate for uniform scale
    setFloat(prog, "uEmission", emission);
    setFloat(prog, "uRoughness", roughness);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, tex);
    setInt(prog, "uTex", 0);
    mesh.draw();
}

void drawMeshShadow(const Mesh& mesh, const Mat4& model){
    glUseProgram(g.progShadow);
    setMat4(g.progShadow, "uModel", model);
    mesh.draw();
}

void renderScene(bool shadowPass){
    Mat4 identity = Mat4::identity();

    if(shadowPass){
        // terrain
        drawMeshShadow(g.meshTerrain, identity);
        drawMeshShadow(g.meshMountains, identity);
        drawMeshShadow(g.meshWalls, identity);
        drawMeshShadow(g.meshHouses, identity);
        drawMeshShadow(g.meshMinarets, identity);
        drawMeshShadow(g.meshMarket, identity);
        drawMeshShadow(g.meshTrees, identity);
        drawMeshShadow(g.meshLanterns, identity);
        // walkers
        for(const Walker& w : g.walkers){
            float a = g.time * w.speed + w.phase;
            float px = w.base.x + std::cos(a)*w.routeRadius;
            float pz = w.base.z + std::sin(a*0.83f)*w.routeRadius;
            float ty = terrainHeight(px, pz);
            float yw = std::atan2(-std::sin(a), std::cos(a)) * 180.0f / PI;
            Mat4 m = Mat4::translate(px, ty, pz) * Mat4::rotateY(yw);
            drawMeshShadow(g.meshWalkerTemplate, m);
        }
    } else {
        GLuint prog = g.progMain;
        // terrain
        drawMeshWithTex(g.meshTerrain, g.texStreet, prog, identity, 0, 0.9f);
        // mountains
        drawMeshWithTex(g.meshMountains, g.texWhite, prog, identity, 0, 0.95f);
        // walls
        drawMeshWithTex(g.meshWalls, g.texStone, prog, identity, 0, 0.85f);
        // houses
        drawMeshWithTex(g.meshHouses, g.texPlaster, prog, identity, 0, 0.72f);
        // minarets
        drawMeshWithTex(g.meshMinarets, g.texWhite, prog, identity, 0, 0.65f);
        // market
        drawMeshWithTex(g.meshMarket, g.texTextile, prog, identity, 0, 0.7f);
        // trees
        drawMeshWithTex(g.meshTrees, g.texWhite, prog, identity, 0, 0.9f);
        // lanterns
        float daylight = clampf(0.5f + 0.5f*std::sin(g.dayPhase*TAU), 0, 1);
        float night = 1.0f - daylight;
        float lanternEmission = night * 0.8f;
        drawMeshWithTex(g.meshLanterns, g.texWhite, prog, identity, lanternEmission, 0.4f);
        // walkers
        for(const Walker& w : g.walkers){
            float a = g.time * w.speed + w.phase;
            float px, pz;
            if(w.type == 1){
                // standing
                px = w.base.x; pz = w.base.z;
            } else if(w.type == 2){
                // sitting (bob slightly)
                px = w.base.x; pz = w.base.z;
            } else {
                px = w.base.x + std::cos(a)*w.routeRadius;
                pz = w.base.z + std::sin(a*0.83f)*w.routeRadius;
            }
            float ty = terrainHeight(px, pz);
            float yw = std::atan2(-std::sin(a), std::cos(a)) * 180.0f / PI;
            float sc = w.type == 2 ? 0.7f : 1.0f; // sitting = smaller
            Mat4 m = Mat4::translate(px, ty, pz) * Mat4::rotateY(yw) * Mat4::scale(sc,sc,sc);

            glUseProgram(prog);
            setMat4(prog, "uModel", m);
            setMat3FromMat4(prog, "uNormalMat", m);
            setFloat(prog, "uEmission", 0);
            setFloat(prog, "uRoughness", 0.8f);
            glActiveTexture(GL_TEXTURE0);
            glBindTexture(GL_TEXTURE_2D, g.texWhite);
            setInt(prog, "uTex", 0);
            // set walker color via uniform override? No, the template mesh has white color.
            // We'll tint via the color vertex attribute which is white — that's fine for now
            g.meshWalkerTemplate.draw();
        }
    }
}

void renderSky(){
    glDisable(GL_DEPTH_TEST);
    glUseProgram(g.progSky);

    float daylight = clampf(0.5f + 0.5f*std::sin(g.dayPhase*TAU), 0, 1);
    setFloat(g.progSky, "uDaylight", daylight);
    setFloat(g.progSky, "uTime", g.time);

    float sp = g.dayPhase * TAU;
    setVec3(g.progSky, "uSunScreenDir", {std::cos(sp), 0, std::sin(sp)});

    g.meshSkyQuad.draw();
    glEnable(GL_DEPTH_TEST);
}

// ── HUD TEXT RENDERING ───────────────────────────────────────────────────────
struct HudVertex { float x,y, u,v, r,g_,b,a; };

void drawHudText(const char* text, float x, float y, float scale, float r, float gg, float b, float a=1.0f){
    const int GLYPH_W=6, GLYPH_H=8, COLS=16;
    float TW = COLS*GLYPH_W, TH = 6.0f*GLYPH_H;

    std::vector<HudVertex> verts;
    float cx = x;
    for(const char* p = text; *p; p++){
        int ch = (unsigned char)*p;
        if(ch < 32 || ch > 126){ cx += GLYPH_W*scale; continue; }
        int idx_ = ch - 32;
        int col = idx_ % COLS, row = idx_ / COLS;
        float u0 = col*GLYPH_W/TW, v0 = row*GLYPH_H/TH;
        float u1 = (col+1)*GLYPH_W/TW, v1 = (row+1)*GLYPH_H/TH;
        float gw = GLYPH_W*scale, gh = GLYPH_H*scale;

        verts.push_back({cx,    y,    u0,v0, r,gg,b,a});
        verts.push_back({cx+gw, y,    u1,v0, r,gg,b,a});
        verts.push_back({cx+gw, y+gh, u1,v1, r,gg,b,a});
        verts.push_back({cx,    y,    u0,v0, r,gg,b,a});
        verts.push_back({cx+gw, y+gh, u1,v1, r,gg,b,a});
        verts.push_back({cx,    y+gh, u0,v1, r,gg,b,a});
        cx += gw;
    }
    if(verts.empty()) return;

    glBindVertexArray(g.fontVAO);
    glBindBuffer(GL_ARRAY_BUFFER, g.fontVBO);
    glBufferData(GL_ARRAY_BUFFER, verts.size()*sizeof(HudVertex), verts.data(), GL_DYNAMIC_DRAW);

    // pos
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, sizeof(HudVertex), (void*)0);
    // uv
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, sizeof(HudVertex), (void*)(2*sizeof(float)));
    // color
    glEnableVertexAttribArray(2);
    glVertexAttribPointer(2, 4, GL_FLOAT, GL_FALSE, sizeof(HudVertex), (void*)(4*sizeof(float)));

    glDrawArrays(GL_TRIANGLES, 0, (int)verts.size());
    glBindVertexArray(0);
}

void renderHUD(){
    glDisable(GL_DEPTH_TEST);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

    glUseProgram(g.progHUD);
    Mat4 proj = Mat4::ortho(0, (float)g.width, (float)g.height, 0, -1, 1);
    setMat4(g.progHUD, "uProj", proj);

    // draw translucent bar at top
    setInt(g.progHUD, "uUseTexture", 0);
    {
        float barH = 36.0f;
        HudVertex bar[] = {
            {0, 0, 0,0, 0,0,0,0.55f},
            {(float)g.width, 0, 0,0, 0,0,0,0.55f},
            {(float)g.width, barH, 0,0, 0,0,0,0.35f},
            {0, 0, 0,0, 0,0,0,0.55f},
            {(float)g.width, barH, 0,0, 0,0,0,0.35f},
            {0, barH, 0,0, 0,0,0,0.35f}
        };
        glBindVertexArray(g.fontVAO);
        glBindBuffer(GL_ARRAY_BUFFER, g.fontVBO);
        glBufferData(GL_ARRAY_BUFFER, sizeof(bar), bar, GL_DYNAMIC_DRAW);
        glEnableVertexAttribArray(0);
        glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, sizeof(HudVertex), (void*)0);
        glEnableVertexAttribArray(1);
        glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, sizeof(HudVertex), (void*)(2*sizeof(float)));
        glEnableVertexAttribArray(2);
        glVertexAttribPointer(2, 4, GL_FLOAT, GL_FALSE, sizeof(HudVertex), (void*)(4*sizeof(float)));
        glDrawArrays(GL_TRIANGLES, 0, 6);
        glBindVertexArray(0);
    }

    // text
    setInt(g.progHUD, "uUseTexture", 1);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, g.texFont);
    setInt(g.progHUD, "uTex", 0);

    float hour = std::fmod(g.dayPhase*24.0f+6.0f, 24.0f);
    char hud[300];
    snprintf(hud, sizeof(hud),
        "Harar Jugol  |  %02d:%02d  |  Mode: %s  |  [1-4] Tour  [5] Free  [N] Time(%s)  [H] Help  [ESC] Quit",
        (int)hour, (int)((hour-(int)hour)*60),
        TOUR_NAMES[g.tourMode],
        g.cycleTime ? "on" : "off");

    // shadow
    drawHudText(hud, 12, 10, 2.2f, 0.0f, 0.0f, 0.0f, 0.8f);
    // main text
    drawHudText(hud, 11, 9, 2.2f, 0.98f, 0.92f, 0.72f, 1.0f);

    // subtitle
    drawHudText("UNESCO World Heritage Site, Ethiopia", 11, 27, 1.8f, 0.75f, 0.65f, 0.50f, 0.85f);

    // help overlay
    if(g.showHelp){
        float hx = (float)g.width * 0.3f, hy = (float)g.height * 0.25f;
        // background
        setInt(g.progHUD, "uUseTexture", 0);
        {
            float bw = (float)g.width*0.4f, bh = (float)g.height*0.5f;
            HudVertex bg[] = {
                {hx-10,hy-10,0,0,0.02f,0.02f,0.05f,0.85f},
                {hx+bw,hy-10,0,0,0.02f,0.02f,0.05f,0.85f},
                {hx+bw,hy+bh,0,0,0.02f,0.02f,0.05f,0.85f},
                {hx-10,hy-10,0,0,0.02f,0.02f,0.05f,0.85f},
                {hx+bw,hy+bh,0,0,0.02f,0.02f,0.05f,0.85f},
                {hx-10,hy+bh,0,0,0.02f,0.02f,0.05f,0.85f}
            };
            glBindVertexArray(g.fontVAO);
            glBindBuffer(GL_ARRAY_BUFFER, g.fontVBO);
            glBufferData(GL_ARRAY_BUFFER, sizeof(bg), bg, GL_DYNAMIC_DRAW);
            glEnableVertexAttribArray(0);
            glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, sizeof(HudVertex), (void*)0);
            glEnableVertexAttribArray(1);
            glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, sizeof(HudVertex), (void*)(2*sizeof(float)));
            glEnableVertexAttribArray(2);
            glVertexAttribPointer(2, 4, GL_FLOAT, GL_FALSE, sizeof(HudVertex), (void*)(4*sizeof(float)));
            glDrawArrays(GL_TRIANGLES, 0, 6);
            glBindVertexArray(0);
        }

        setInt(g.progHUD, "uUseTexture", 1);
        glBindTexture(GL_TEXTURE_2D, g.texFont);

        float ls = 22.0f;
        drawHudText("=== HARAR JUGOL CONTROLS ===", hx, hy, 2.2f, 1,0.9f,0.6f);
        drawHudText("WASD    - Move camera",        hx, hy+ls*1, 2.0f, 0.9f,0.9f,0.9f);
        drawHudText("Arrows  - Look around",         hx, hy+ls*2, 2.0f, 0.9f,0.9f,0.9f);
        drawHudText("Q/E     - Down / Up",            hx, hy+ls*3, 2.0f, 0.9f,0.9f,0.9f);
        drawHudText("Shift   - Sprint",               hx, hy+ls*4, 2.0f, 0.9f,0.9f,0.9f);
        drawHudText("[1] Aerial Tour",                 hx, hy+ls*6, 2.0f, 0.8f,0.95f,0.8f);
        drawHudText("[2] Street Walk",                 hx, hy+ls*7, 2.0f, 0.8f,0.95f,0.8f);
        drawHudText("[3] Gate Tour",                   hx, hy+ls*8, 2.0f, 0.8f,0.95f,0.8f);
        drawHudText("[4] Market Tour",                 hx, hy+ls*9, 2.0f, 0.8f,0.95f,0.8f);
        drawHudText("[5] Free Camera",                 hx, hy+ls*10, 2.0f, 0.8f,0.95f,0.8f);
        drawHudText("[N] Toggle day/night cycle",      hx, hy+ls*12, 2.0f, 0.9f,0.8f,0.7f);
        drawHudText("[H] Toggle this help",            hx, hy+ls*13, 2.0f, 0.9f,0.8f,0.7f);
        drawHudText("[ESC] Quit",                      hx, hy+ls*14, 2.0f, 0.9f,0.8f,0.7f);
    }

    glDisable(GL_BLEND);
    glEnable(GL_DEPTH_TEST);
}

// ============================================================================
// CAMERA & TOUR SYSTEM
// ============================================================================
void updateCamera(float dt){
    g.tourTime += dt;

    switch(g.tourMode){
    case TOUR_AERIAL: {
        float t = g.tourTime * 0.08f;
        float r = 48.0f + 8.0f*std::sin(t*1.3f);
        float h = 22.0f + 6.0f*std::sin(t*0.9f);
        g.camera = {std::cos(t)*r, h, std::sin(t)*r};
        g.yaw = std::atan2(-g.camera.x, -g.camera.z) * 180.0f/PI;
        g.pitch = -15.0f - 5.0f*std::sin(t*1.1f);
    } break;

    case TOUR_STREET: {
        float t = g.tourTime * 0.12f;
        float streetR = 15.0f + 8.0f*std::sin(t*0.7f);
        float px = std::cos(t*0.6f)*streetR;
        float pz = std::sin(t*0.4f)*streetR;
        float ty = terrainHeight(px, pz);
        g.camera = {px, ty+2.0f, pz};
        g.yaw = std::fmod(t*25.0f, 360.0f);
        g.pitch = -5.0f;
    } break;

    case TOUR_GATE: {
        int gateIdx[] = {0, 2, 4, 6, 8};
        float period = 8.0f;
        int gateNum = ((int)(g.tourTime / period)) % 5;
        float phase = std::fmod(g.tourTime, period) / period;

        int gi = gateIdx[gateNum];
        Vec2 a = g.wall[gi];
        Vec2 b = g.wall[(gi+1)%g.wall.size()];
        float mx = (a.x+b.x)*0.5f, mz = (a.y+b.y)*0.5f;
        float ty = terrainHeight(mx, mz);

        // approach and retreat
        float dist = 12.0f - 6.0f*std::sin(phase*PI);
        float angle = std::atan2(mz, mx);
        g.camera = {mx + std::cos(angle)*dist, ty+4.0f, mz + std::sin(angle)*dist};
        g.yaw = std::atan2(-(g.camera.x-mx), -(g.camera.z-mz))*180.0f/PI;
        g.pitch = -8.0f;
    } break;

    case TOUR_MARKET: {
        float t = g.tourTime * 0.15f;
        float r = 8.0f + 3.0f*std::sin(t*1.5f);
        float ty = terrainHeight(std::cos(t)*r, std::sin(t)*r);
        g.camera = {std::cos(t)*r, ty+2.2f, std::sin(t)*r};
        g.yaw = std::atan2(-g.camera.x, -g.camera.z)*180.0f/PI + 180.0f;
        g.pitch = -8.0f - 3.0f*std::sin(t*0.8f);
    } break;

    case TOUR_FREE: {
        float yr = g.yaw * PI / 180.0f;
        Vec3 fwd = {std::sin(yr), 0, std::cos(yr)};
        Vec3 right = {std::cos(yr), 0, -std::sin(yr)};
        float spd = (GetKeyState(VK_SHIFT) & 0x8000) ? 22.0f : 9.0f;
        if(g.keys['W']) g.camera += fwd * (spd*dt);
        if(g.keys['S']) g.camera += fwd * (-spd*dt);
        if(g.keys['D']) g.camera += right * (spd*dt);
        if(g.keys['A']) g.camera += right * (-spd*dt);
        if(g.keys['Q']) g.camera.y -= spd*dt;
        if(g.keys['E']) g.camera.y += spd*dt;
        if(g.keys[VK_LEFT])  g.yaw += 70*dt;
        if(g.keys[VK_RIGHT]) g.yaw -= 70*dt;
        if(g.keys[VK_UP])    g.pitch += 50*dt;
        if(g.keys[VK_DOWN])  g.pitch -= 50*dt;
        // mouse look
        g.yaw -= g.mouseDX * 0.15f;
        g.pitch += g.mouseDY * 0.15f;
        g.pitch = clampf(g.pitch, -85, 55);
        g.camera.y = clampf(g.camera.y, 1.5f, 50.0f);
    } break;

    default: break;
    }

    g.mouseDX = 0; g.mouseDY = 0;
}

// ============================================================================
// MAIN RENDER FRAME
// ============================================================================
void drawFrame(){
    float daylight = clampf(0.5f + 0.5f*std::sin(g.dayPhase*TAU), 0, 1);
    float night = 1.0f - daylight;
    float golden = std::max(0.0f, 1.0f - std::abs(daylight-0.55f)*5.0f);

    // ── Sun direction ────────────────────────────────────────────────────────
    float sp = g.dayPhase * TAU;
    Vec3 sunDir = normalize({std::cos(sp), 0.4f+daylight*0.6f, std::sin(sp)});

    // ── Light-space matrix (for shadows) ─────────────────────────────────────
    float shadowExtent = 70.0f;
    Mat4 lightProj = Mat4::ortho(-shadowExtent, shadowExtent, -shadowExtent, shadowExtent, 1.0f, 200.0f);
    Vec3 lightTarget = {0, 4, 0};
    Vec3 lightPos = lightTarget + sunDir * 80.0f;
    Mat4 lightView = Mat4::lookAt(lightPos, lightTarget, {0,1,0});
    Mat4 lightSpace = lightProj * lightView;

    // ── Shadow pass ──────────────────────────────────────────────────────────
    glViewport(0, 0, g.shadowSize, g.shadowSize);
    glBindFramebuffer(GL_FRAMEBUFFER, g.shadowFBO);
    glClear(GL_DEPTH_BUFFER_BIT);
    glCullFace(GL_FRONT); // reduce peter-panning
    glUseProgram(g.progShadow);
    setMat4(g.progShadow, "uLightSpace", lightSpace);
    renderScene(true);
    glCullFace(GL_BACK);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    // ── Main pass ────────────────────────────────────────────────────────────
    glViewport(0, 0, g.width, g.height);

    // sky color for clear
    float sr = 0.04f + daylight*0.38f + golden*0.18f;
    float sg_ = 0.05f + daylight*0.48f + golden*0.06f;
    float sb = 0.08f + daylight*0.62f - golden*0.08f;
    glClearColor(sr, sg_, sb, 1);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    // camera matrices
    float pr = g.pitch * PI / 180.0f;
    float yr = g.yaw * PI / 180.0f;
    Vec3 lookDir = {
        std::sin(yr)*std::cos(pr),
        std::sin(pr),
        std::cos(yr)*std::cos(pr)
    };
    Mat4 view = Mat4::lookAt(g.camera, g.camera + lookDir, {0,1,0});
    Mat4 proj = Mat4::perspective(62.0f, (float)g.width/std::max(1,g.height), 0.2f, 300.0f);

    // sky
    renderSky();

    // setup main shader uniforms
    glUseProgram(g.progMain);
    setMat4(g.progMain, "uView", view);
    setMat4(g.progMain, "uProjection", proj);
    setMat4(g.progMain, "uLightSpace", lightSpace);
    setVec3(g.progMain, "uCamPos", g.camera);
    setVec3(g.progMain, "uSunDir", sunDir);

    // sun color — warm golden hour
    Vec3 sunColor = {
        0.30f+daylight*0.80f+golden*0.30f,
        0.25f+daylight*0.72f+golden*0.10f,
        0.20f+daylight*0.55f-golden*0.08f
    };
    setVec3(g.progMain, "uSunColor", sunColor);
    setVec3(g.progMain, "uAmbient", {0.08f+daylight*0.22f, 0.07f+daylight*0.20f, 0.09f+daylight*0.18f});
    setFloat(g.progMain, "uDaylight", daylight);
    setFloat(g.progMain, "uTime", g.time);

    // fog
    Vec3 fogColor = {sr*0.95f+0.02f, sg_*0.95f+0.02f, sb*0.95f+0.02f};
    setVec3(g.progMain, "uFogColor", fogColor);
    setFloat(g.progMain, "uFogStart", 65.0f);
    setFloat(g.progMain, "uFogEnd", 200.0f);

    // shadow map texture on unit 1
    glActiveTexture(GL_TEXTURE1);
    glBindTexture(GL_TEXTURE_2D, g.shadowTex);
    setInt(g.progMain, "uShadow", 1);

    // point lights (lanterns) at night
    int plCount = 0;
    if(night > 0.15f){
        char buf[64];
        for(int i=0; i<(int)g.lamps.size() && plCount < 12; i++){
            float flicker = 0.85f + 0.15f*std::sin(g.time*4.5f + g.lamps[i].phase);
            snprintf(buf, sizeof(buf), "uPLPos[%d]", plCount);
            setVec3(g.progMain, buf, g.lamps[i].pos);
            snprintf(buf, sizeof(buf), "uPLCol[%d]", plCount);
            setVec3(g.progMain, buf, {night*1.2f*flicker, night*0.55f*flicker, night*0.20f*flicker});
            plCount++;
        }
    }
    setInt(g.progMain, "uPLCount", plCount);

    renderScene(false);

    // HUD
    renderHUD();

    SwapBuffers(g.dc);
}

void update(float dt){
    g.time += dt;
    if(g.cycleTime) g.dayPhase = std::fmod(g.dayPhase + dt*0.014f, 1.0f);
    updateCamera(dt);
}

// ============================================================================
// WIN32 BOILERPLATE
// ============================================================================
LRESULT CALLBACK wndProc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp){
    switch(msg){
    case WM_SIZE:
        g.width = LOWORD(lp); g.height = HIWORD(lp);
        return 0;
    case WM_CLOSE:
        g.running = false; DestroyWindow(hwnd); return 0;
    case WM_DESTROY:
        g.running = false; PostQuitMessage(0); return 0;
    case WM_KEYDOWN:
        if(wp < 256){
            if(!g.keys[wp]){
                if(wp == VK_ESCAPE) g.running = false;
                if(wp == '1'){ g.tourMode = TOUR_AERIAL; g.tourTime=0; }
                if(wp == '2'){ g.tourMode = TOUR_STREET; g.tourTime=0; }
                if(wp == '3'){ g.tourMode = TOUR_GATE; g.tourTime=0; }
                if(wp == '4'){ g.tourMode = TOUR_MARKET; g.tourTime=0; }
                if(wp == '5'){ g.tourMode = TOUR_FREE; }
                if(wp == 'N') g.cycleTime = !g.cycleTime;
                if(wp == 'H') g.showHelp = !g.showHelp;
            }
            g.keys[wp] = true;
        }
        return 0;
    case WM_KEYUP:
        if(wp < 256) g.keys[wp] = false;
        return 0;
    case WM_MOUSEMOVE: {
        int nx = LOWORD(lp), ny = HIWORD(lp);
        if(g.mouseRight){
            g.mouseDX += (float)(nx - g.mouseX);
            g.mouseDY += (float)(ny - g.mouseY);
        }
        g.mouseX = nx; g.mouseY = ny;
    } return 0;
    case WM_RBUTTONDOWN: g.mouseRight = true; SetCapture(hwnd); return 0;
    case WM_RBUTTONUP:   g.mouseRight = false; ReleaseCapture(); return 0;
    default: return DefWindowProc(hwnd, msg, wp, lp);
    }
}

bool initWindow(HINSTANCE inst){
    WNDCLASSA wc{};
    wc.style = CS_OWNDC;
    wc.lpfnWndProc = wndProc;
    wc.hInstance = inst;
    wc.lpszClassName = "HararJugolWnd";
    wc.hCursor = LoadCursor(nullptr, IDC_ARROW);
    if(!RegisterClassA(&wc)) return false;

    DWORD style = WS_OVERLAPPEDWINDOW | WS_VISIBLE;
    RECT r{0, 0, g.width, g.height};
    AdjustWindowRect(&r, style, FALSE);
    g.hwnd = CreateWindowA(wc.lpszClassName,
        "Harar Jugol - Historic Walled City of Ethiopia [Modern OpenGL]",
        style, CW_USEDEFAULT, CW_USEDEFAULT,
        r.right-r.left, r.bottom-r.top,
        nullptr, nullptr, inst, nullptr);
    if(!g.hwnd) return false;
    g.dc = GetDC(g.hwnd);

    PIXELFORMATDESCRIPTOR pfd{};
    pfd.nSize = sizeof(pfd);
    pfd.nVersion = 1;
    pfd.dwFlags = PFD_DRAW_TO_WINDOW | PFD_SUPPORT_OPENGL | PFD_DOUBLEBUFFER;
    pfd.iPixelType = PFD_TYPE_RGBA;
    pfd.cColorBits = 32;
    pfd.cDepthBits = 24;
    pfd.cStencilBits = 8;
    pfd.iLayerType = PFD_MAIN_PLANE;
    int pf = ChoosePixelFormat(g.dc, &pfd);
    if(!pf || !SetPixelFormat(g.dc, pf, &pfd)) return false;

    // create initial context to get wglCreateContextAttribsARB
    HGLRC tempRC = wglCreateContext(g.dc);
    if(!tempRC) return false;
    wglMakeCurrent(g.dc, tempRC);

    // try to create modern context
    typedef HGLRC (WINAPI *PFNWGLCREATECONTEXTATTRIBSARBPROC)(HDC,HGLRC,const int*);
    auto wglCreateContextAttribsARB = (PFNWGLCREATECONTEXTATTRIBSARBPROC)
        wglGetProcAddress("wglCreateContextAttribsARB");

    if(wglCreateContextAttribsARB){
        #define WGL_CONTEXT_MAJOR_VERSION_ARB 0x2091
        #define WGL_CONTEXT_MINOR_VERSION_ARB 0x2092
        #define WGL_CONTEXT_PROFILE_MASK_ARB 0x9126
        #define WGL_CONTEXT_COMPATIBILITY_PROFILE_BIT_ARB 0x0002
        int attribs[] = {
            WGL_CONTEXT_MAJOR_VERSION_ARB, 3,
            WGL_CONTEXT_MINOR_VERSION_ARB, 3,
            WGL_CONTEXT_PROFILE_MASK_ARB, WGL_CONTEXT_COMPATIBILITY_PROFILE_BIT_ARB,
            0
        };
        HGLRC newRC = wglCreateContextAttribsARB(g.dc, nullptr, attribs);
        if(newRC){
            wglMakeCurrent(nullptr, nullptr);
            wglDeleteContext(tempRC);
            wglMakeCurrent(g.dc, newRC);
            g.rc = newRC;
        } else {
            g.rc = tempRC; // fallback
        }
    } else {
        g.rc = tempRC;
    }

    return true;
}

void initGL(){
    // load GLAD
    if(!gladLoadGL()){
        MessageBoxA(nullptr, "Failed to initialize GLAD/OpenGL.", "Harar Jugol", MB_ICONERROR);
        g.running = false;
        return;
    }

    // check version
    if(GLVersion.major < 3 || (GLVersion.major == 3 && GLVersion.minor < 3)){
        char msg[256];
        snprintf(msg, sizeof(msg), "OpenGL 3.3 required. Got %d.%d", GLVersion.major, GLVersion.minor);
        MessageBoxA(nullptr, msg, "Harar Jugol", MB_ICONERROR);
        g.running = false;
        return;
    }

    glEnable(GL_DEPTH_TEST);
    glEnable(GL_CULL_FACE);
    glCullFace(GL_BACK);
    glFrontFace(GL_CCW);

    // compile shaders
    g.progMain   = createProgram(VERT_MAIN, FRAG_MAIN);
    g.progShadow = createProgram(VERT_SHADOW, FRAG_SHADOW);
    g.progSky    = createProgram(VERT_SKY, FRAG_SKY);
    g.progHUD    = createProgram(VERT_HUD, FRAG_HUD);

    // textures
    initTextures();
    g.texFont = createFontTexture();

    // font VAO/VBO for HUD
    glGenVertexArrays(1, &g.fontVAO);
    glGenBuffers(1, &g.fontVBO);

    // shadow map
    initShadowMap();

    // scene
    initScene();

    // build meshes
    buildTerrain(g.meshTerrain);
    buildMountains(g.meshMountains);
    buildWalls(g.meshWalls);
    buildHouses(g.meshHouses);
    buildMinarets(g.meshMinarets);
    buildMarket(g.meshMarket);
    buildTrees(g.meshTrees);
    buildWalkerTemplate(g.meshWalkerTemplate);
    buildLanterns(g.meshLanterns);
    buildSkyQuad(g.meshSkyQuad);
}

void shutdown(){
    g.meshTerrain.destroy();
    g.meshMountains.destroy();
    g.meshWalls.destroy();
    g.meshHouses.destroy();
    g.meshMinarets.destroy();
    g.meshMarket.destroy();
    g.meshTrees.destroy();
    g.meshWalkerTemplate.destroy();
    g.meshLanterns.destroy();
    g.meshSkyQuad.destroy();

    if(g.fontVAO) glDeleteVertexArrays(1, &g.fontVAO);
    if(g.fontVBO) glDeleteBuffers(1, &g.fontVBO);
    if(g.shadowFBO) glDeleteFramebuffers(1, &g.shadowFBO);
    if(g.shadowTex) glDeleteTextures(1, &g.shadowTex);

    if(g.progMain) glDeleteProgram(g.progMain);
    if(g.progShadow) glDeleteProgram(g.progShadow);
    if(g.progSky) glDeleteProgram(g.progSky);
    if(g.progHUD) glDeleteProgram(g.progHUD);

    if(g.rc){
        wglMakeCurrent(nullptr, nullptr);
        wglDeleteContext(g.rc);
    }
    if(g.hwnd && g.dc) ReleaseDC(g.hwnd, g.dc);
}

} // namespace

// ============================================================================
// ENTRY POINT
// ============================================================================
int WINAPI WinMain(HINSTANCE inst, HINSTANCE, LPSTR, int){
    if(!initWindow(inst)){
        MessageBoxA(nullptr, "Failed to create OpenGL window.", "Harar Jugol", MB_ICONERROR);
        return 1;
    }
    initGL();
    if(!g.running) return 1;

    LARGE_INTEGER freq{}, prev{};
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&prev);
    MSG msg{};

    while(g.running){
        while(PeekMessage(&msg, nullptr, 0, 0, PM_REMOVE)){
            TranslateMessage(&msg);
            DispatchMessage(&msg);
        }
        LARGE_INTEGER now{};
        QueryPerformanceCounter(&now);
        float dt = clampf(
            static_cast<float>(now.QuadPart - prev.QuadPart) / static_cast<float>(freq.QuadPart),
            0, 0.05f);
        prev = now;
        update(dt);
        drawFrame();
    }

    shutdown();
    return 0;
}