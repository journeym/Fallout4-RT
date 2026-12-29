// Standalone test of rhi\fg\f4fg: a Direct3D 12 scene with depth, motion vectors and a HUD layer, rendered at a capped
// rate and presented through f4fg (DLSS Frame Generation on NGX). Reports the presented frame rate and the spacing of
// the presents, and saves a generated picture with the two rendered ones around it.
//
//   fgtest [-fg N] [-seconds S] [-fps F] [-sync 0|1] [-w W -h H] [-hud 0|1] [-uir 0|1] [-shots DIR] [-spin MS]
//     -fg 1: no generation (frames still go through f4fg's presenting thread); 2, 3, 4: one, two, three generated frames
//     -hud 1: the HUD-less picture and the HUD layer are handed over as well   -uir 1: UI recomposition (create-time)
//     -spin MS: burn MS milliseconds of processor time a frame (a stand-in for a processor-bound game)
//     -ceiling N: f4fg picks the multiplier (up to -fg) that fits under N presents a second   -fps2 F: the cap becomes F half way through
//     -fg 0: the picture is copied to the back buffer and presented by the test itself (no f4fg thread: as the game without F4RHI_FG)
//     -reflex M: rhi\fg\f4reflex. -1 (default): NvAPI not touched; 0: sleep point and markers only (for the latency figures); 1: low latency; 2: with boost
//     -rlimit 1: the cap (-fps) is kept by the Reflex sleep point (minimum frame interval) and not by the test's own timer
//     -capat 1: the test's own cap waits just before Present (where F4RHI_FPSCAP waits) and not at the start of the frame
//     -oob V: what the presenting thread tells the driver about each picture. 0: nothing (the host marks present start and end around f4fg::Present);
//             1: the host as 0, and an async out-of-band present start and end for every picture; 2: an async present start and end for every picture, none from the host
//             3 and 4: as 1 after declaring the queue out of band to the driver (3: for presenting, 4: for rendering and presenting)
//     -gpu N: the ground is drawn N times over itself (a stand-in for a game bound by the graphics card)
//     -slack F: f4fg::SetSlack   -fstart 2: f4fg::FrameStart with justInTime; 0: it is not called (the wait for the card happens in f4fg::Present, as before stage 4)
//     -rmark 1: NV_SET_SLEEP_MODE_PARAMS::bUseMarkersToOptimize
// Conventions are the game's on purpose: depth 0..1 not reversed, motion = previous UV minus current UV (y down), no jitter.
#include <windows.h>
#include <wrl/client.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <d3dcompiler.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "../f4fg.h"
#include "../f4reflex.h"

using Microsoft::WRL::ComPtr;

static FILE* g_log;
static void Say(const char* format, ...)
{
    char line[1024]; va_list a; va_start(a, format); vsnprintf(line, sizeof line, format, a); va_end(a);
    printf("%s\n", line); fflush(stdout); if (g_log) { fprintf(g_log, "%s\n", line); fflush(g_log); }
}
static void SayLine(const char* line) { Say("%s", line); }
static double Now() { static LARGE_INTEGER f = {}; if (!f.QuadPart) QueryPerformanceFrequency(&f); LARGE_INTEGER c; QueryPerformanceCounter(&c); return (double)c.QuadPart / (double)f.QuadPart; }
#define CHECK(hr, what) do { HRESULT h_ = (hr); if (FAILED(h_)) { Say("FAILED %s: 0x%08lx", what, h_); return 1; } } while (0)

// ---- matrices: float[16], row-major, row vectors (v' = v * M) --------------------------------------------------------
struct M4 { float m[16]; };
static M4 Identity() { M4 r = {}; r.m[0] = r.m[5] = r.m[10] = r.m[15] = 1; return r; }
static M4 Mul(const M4& a, const M4& b) { M4 r; for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) { float v = 0; for (int k = 0; k < 4; ++k) v += a.m[i * 4 + k] * b.m[k * 4 + j]; r.m[i * 4 + j] = v; } return r; }
static M4 Translate(float x, float y, float z) { M4 r = Identity(); r.m[12] = x; r.m[13] = y; r.m[14] = z; return r; }
static M4 Scale(float x, float y, float z) { M4 r = Identity(); r.m[0] = x; r.m[5] = y; r.m[10] = z; return r; }
static M4 RotY(float a) { M4 r = Identity(); float c = cosf(a), s = sinf(a); r.m[0] = c; r.m[2] = -s; r.m[8] = s; r.m[10] = c; return r; }
static M4 RotX(float a) { M4 r = Identity(); float c = cosf(a), s = sinf(a); r.m[5] = c; r.m[6] = s; r.m[9] = -s; r.m[10] = c; return r; }
static M4 Perspective(float fovY, float aspect, float n, float f) { M4 r = {}; float ys = 1.0f / tanf(fovY * 0.5f); r.m[0] = ys / aspect; r.m[5] = ys; r.m[10] = f / (f - n); r.m[11] = 1; r.m[14] = -n * f / (f - n); return r; }
static M4 Inverse(const M4& in)
{
    double a[4][8]; for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) { a[i][j] = in.m[i * 4 + j]; a[i][j + 4] = i == j ? 1 : 0; }
    for (int c = 0; c < 4; ++c) { int p = c; for (int r = c + 1; r < 4; ++r) if (fabs(a[r][c]) > fabs(a[p][c])) p = r; for (int j = 0; j < 8; ++j) std::swap(a[c][j], a[p][j]);
        double d = a[c][c]; if (fabs(d) < 1e-20) return Identity(); for (int j = 0; j < 8; ++j) a[c][j] /= d;
        for (int r = 0; r < 4; ++r) if (r != c) { double f = a[r][c]; for (int j = 0; j < 8; ++j) a[r][j] -= f * a[c][j]; } }
    M4 o; for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) o.m[i * 4 + j] = (float)a[i][j + 4]; return o;
}
struct Camera { float pos[3], right[3], up[3], fwd[3]; M4 view; };
static Camera CameraAt(double t)
{
    Camera c; float yaw = 0.45f * sinf((float)t * 0.9f); float cy = cosf(yaw), sy = sinf(yaw);
    c.pos[0] = 6.0f * sinf((float)t * 0.7f); c.pos[1] = 2.2f + 0.3f * sinf((float)t * 1.3f); c.pos[2] = -14.0f + 2.0f * sinf((float)t * 0.5f);
    c.fwd[0] = sy; c.fwd[1] = 0; c.fwd[2] = cy; c.right[0] = cy; c.right[1] = 0; c.right[2] = -sy; c.up[0] = 0; c.up[1] = 1; c.up[2] = 0;
    M4 v = Identity(); for (int i = 0; i < 3; ++i) { v.m[i * 4 + 0] = c.right[i]; v.m[i * 4 + 1] = c.up[i]; v.m[i * 4 + 2] = c.fwd[i]; }
    for (int j = 0; j < 3; ++j) { const float* axis = j == 0 ? c.right : j == 1 ? c.up : c.fwd; v.m[12 + j] = -(axis[0] * c.pos[0] + axis[1] * c.pos[1] + axis[2] * c.pos[2]); }
    c.view = v; return c;
}
const int kCubes = 121;
static M4 ObjectAt(int i, double t)   // 0: the ground; the rest: a field of boxes, every third one moving
{
    if (i == 0) return Mul(Scale(60, 0.1f, 60), Translate(0, -0.1f, 10));
    int k = i - 1, gx = k % 12, gz = k / 12; float x = (gx - 5.5f) * 3.0f, z = gz * 3.0f - 4.0f, h = 0.6f + 0.35f * ((k * 7) % 5);
    M4 m = Scale(0.6f, h, 0.6f); float y = h;
    if (k % 3 == 0) { m = Mul(m, RotY((float)t * (1.5f + (k % 4)))); y += 1.2f + 1.0f * sinf((float)t * 3.0f + k); x += 1.2f * sinf((float)t * 2.2f + k * 0.7f); }
    if (k % 7 == 3) m = Mul(m, RotX((float)t * 2.5f));
    return Mul(m, Translate(x, y, z));
}

static const char kShaders[] = R"(
#pragma pack_matrix(row_major)
cbuffer Draw : register(b0) { float4x4 world; float4x4 viewProj; float4x4 prevWorld; float4x4 prevViewProj; float4 tint; };
struct VsOut { float4 pos : SV_Position; float4 cur : TEXCOORD0; float4 prev : TEXCOORD1; float3 normal : TEXCOORD2; float3 wpos : TEXCOORD3; float3 local : TEXCOORD4; };
VsOut SceneVs(float3 p : POSITION, float3 n : NORMAL)
{
    VsOut o; float4 w = mul(float4(p, 1), world); o.pos = mul(w, viewProj); o.cur = o.pos; o.prev = mul(mul(float4(p, 1), prevWorld), prevViewProj);
    o.normal = mul(float4(n, 0), world).xyz; o.wpos = w.xyz; o.local = p; return o;
}
struct PsOut { float4 colour : SV_Target0; float2 motion : SV_Target1; };
PsOut ScenePs(VsOut i)
{
    PsOut o; float3 n = normalize(i.normal); float light = 0.35 + 0.65 * saturate(dot(n, normalize(float3(0.4, 0.8, -0.45))));
    float3 q = tint.a > 0.5 ? i.wpos * 0.5 : i.local * 2.0;   // the ground is patterned in world space, boxes in their own
    float check = fmod(abs(floor(q.x + 100) + floor(q.y + 100) + floor(q.z + 100)), 2.0);
    o.colour = float4(tint.rgb * light * (0.55 + 0.45 * check), 1);
    float2 cur = i.cur.xy / i.cur.w, prev = i.prev.xy / i.prev.w;
    o.motion = float2(prev.x - cur.x, cur.y - prev.y) * 0.5;   // previous UV minus current UV, y down
    return o;
}
struct UiOut { float4 pos : SV_Position; float4 colour : COLOR0; };
UiOut UiVs(float2 p : POSITION, float4 c : COLOR0) { UiOut o; o.pos = float4(p, 0, 1); o.colour = c; return o; }
float4 UiPs(UiOut i) : SV_Target0 { return float4(i.colour.rgb * i.colour.a, i.colour.a); }   // premultiplied
)";

struct UiVertex { float x, y, r, g, b, a; };
static void Quad(std::vector<UiVertex>& v, float x0, float y0, float x1, float y1, float r, float g, float b, float a)   // in pixels of a 1920x1080 layout, y down
{
    auto nx = [](float x) { return x / 960.0f - 1.0f; }; auto ny = [](float y) { return 1.0f - y / 540.0f; };
    UiVertex q[6] = { { nx(x0), ny(y0), r, g, b, a }, { nx(x1), ny(y0), r, g, b, a }, { nx(x0), ny(y1), r, g, b, a }, { nx(x1), ny(y0), r, g, b, a }, { nx(x1), ny(y1), r, g, b, a }, { nx(x0), ny(y1), r, g, b, a } };
    v.insert(v.end(), q, q + 6);
}
static void BuildHud(std::vector<UiVertex>& v, double t, float yaw)
{
    v.clear();
    Quad(v, 952, 539, 968, 541, 0.2f, 1, 0.3f, 1); Quad(v, 959, 532, 961, 548, 0.2f, 1, 0.3f, 1);                 // crosshair
    Quad(v, 60, 960, 460, 1030, 0, 0.05f, 0, 0.55f);                                                             // translucent panel
    Quad(v, 70, 990, 70 + 380 * (0.5f + 0.45f * sinf((float)t * 0.8f)), 1010, 0.2f, 1, 0.3f, 1);                  // a bar that changes
    for (int i = 0; i < 12; ++i) Quad(v, 70.0f + i * 14, 968, 78.0f + i * 14, 982, 0.2f, 1, 0.3f, (i % 3) ? 1.0f : 0.5f);   // fine static detail ("text")
    Quad(v, 560, 40, 1360, 44, 0.2f, 1, 0.3f, 0.8f);                                                             // compass rail
    for (int i = -40; i <= 40; ++i) { float x = 960 + i * 40 - yaw * 1400.0f; if (x < 566 || x > 1354) continue; Quad(v, x - 1.5f, 44, x + 1.5f, (i % 5) ? 56.0f : 70.0f, 0.2f, 1, 0.3f, 1); }   // ticks that slide with the view
    Quad(v, 1700, 60, 1860, 100, 0.9f, 0.1f, 0.1f, 0.35f);                                                       // a faint static box
}

// ---- small Direct3D 12 helpers ---------------------------------------------------------------------------------------
static ComPtr<ID3D12Device> g_dev; static ComPtr<ID3D12CommandQueue> g_queue; static ComPtr<ID3D12Fence> g_fence; static UINT64 g_fenceValue;
static void Barrier(ID3D12GraphicsCommandList* l, ID3D12Resource* r, D3D12_RESOURCE_STATES a, D3D12_RESOURCE_STATES b)
{
    if (a == b) return; D3D12_RESOURCE_BARRIER x = {}; x.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION; x.Transition.pResource = r; x.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    x.Transition.StateBefore = a; x.Transition.StateAfter = b; l->ResourceBarrier(1, &x);
}
static UINT64 Submit(ID3D12GraphicsCommandList* l) { l->Close(); ID3D12CommandList* x[] = { l }; g_queue->ExecuteCommandLists(1, x); UINT64 v = ++g_fenceValue; g_queue->Signal(g_fence.Get(), v); return v; }
static void WaitFor(UINT64 v) { if (g_fence->GetCompletedValue() >= v) return; HANDLE e = CreateEventA(nullptr, FALSE, FALSE, nullptr); g_fence->SetEventOnCompletion(v, e); WaitForSingleObject(e, 10000); CloseHandle(e); }
static HRESULT Texture(UINT w, UINT h, DXGI_FORMAT format, D3D12_RESOURCE_FLAGS flags, const D3D12_CLEAR_VALUE* clear, ComPtr<ID3D12Resource>& out)
{
    D3D12_HEAP_PROPERTIES heap = {}; heap.Type = D3D12_HEAP_TYPE_DEFAULT; D3D12_RESOURCE_DESC d = {}; d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D; d.Width = w; d.Height = h; d.DepthOrArraySize = 1; d.MipLevels = 1;
    d.Format = format; d.SampleDesc.Count = 1; d.Flags = flags; return g_dev->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_COMMON, clear, IID_PPV_ARGS(&out));
}
static HRESULT UploadBuffer(UINT64 size, ComPtr<ID3D12Resource>& out, void** mapped)
{
    D3D12_HEAP_PROPERTIES heap = {}; heap.Type = D3D12_HEAP_TYPE_UPLOAD; D3D12_RESOURCE_DESC d = {}; d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER; d.Width = size; d.Height = 1; d.DepthOrArraySize = 1; d.MipLevels = 1;
    d.SampleDesc.Count = 1; d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR; HRESULT hr = g_dev->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&out));
    if (SUCCEEDED(hr) && mapped) hr = out->Map(0, nullptr, mapped); return hr;
}
// Reads an RGBA8 texture back (it is in `state` and stays there). Blocks until the card has done it.
static bool ReadBack(ID3D12Resource* texture, D3D12_RESOURCE_STATES state, UINT w, UINT h, std::vector<unsigned char>& out)
{
    D3D12_RESOURCE_DESC td = texture->GetDesc(); D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp; UINT64 total = 0; g_dev->GetCopyableFootprints(&td, 0, 1, 0, &fp, nullptr, nullptr, &total);
    D3D12_HEAP_PROPERTIES heap = {}; heap.Type = D3D12_HEAP_TYPE_READBACK; D3D12_RESOURCE_DESC d = {}; d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER; d.Width = total; d.Height = 1; d.DepthOrArraySize = 1; d.MipLevels = 1; d.SampleDesc.Count = 1; d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    ComPtr<ID3D12Resource> buffer; if (FAILED(g_dev->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&buffer)))) return false;
    ComPtr<ID3D12CommandAllocator> a; ComPtr<ID3D12GraphicsCommandList> l; g_dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&a)); g_dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, a.Get(), nullptr, IID_PPV_ARGS(&l));
    Barrier(l.Get(), texture, state, D3D12_RESOURCE_STATE_COPY_SOURCE);
    D3D12_TEXTURE_COPY_LOCATION dst = {}; dst.pResource = buffer.Get(); dst.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT; dst.PlacedFootprint = fp;
    D3D12_TEXTURE_COPY_LOCATION src = {}; src.pResource = texture; src.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX; l->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
    Barrier(l.Get(), texture, D3D12_RESOURCE_STATE_COPY_SOURCE, state); WaitFor(Submit(l.Get()));
    void* p = nullptr; if (FAILED(buffer->Map(0, nullptr, &p))) return false; out.resize((size_t)w * h * 4);
    for (UINT y = 0; y < h; ++y) memcpy(&out[(size_t)y * w * 4], (const unsigned char*)p + fp.Offset + (size_t)y * fp.Footprint.RowPitch, (size_t)w * 4);
    buffer->Unmap(0, nullptr); return true;
}
static void SaveBmp(const std::string& path, const std::vector<unsigned char>& rgba, UINT w, UINT h)
{
    FILE* f = nullptr; fopen_s(&f, path.c_str(), "wb"); if (!f) return; UINT row = (w * 3 + 3) & ~3u;
    BITMAPFILEHEADER fh = {}; fh.bfType = 0x4d42; fh.bfOffBits = sizeof fh + sizeof(BITMAPINFOHEADER); fh.bfSize = fh.bfOffBits + row * h;
    BITMAPINFOHEADER ih = {}; ih.biSize = sizeof ih; ih.biWidth = (LONG)w; ih.biHeight = -(LONG)h; ih.biPlanes = 1; ih.biBitCount = 24; fwrite(&fh, sizeof fh, 1, f); fwrite(&ih, sizeof ih, 1, f);
    std::vector<unsigned char> line(row); for (UINT y = 0; y < h; ++y) { for (UINT x = 0; x < w; ++x) { const unsigned char* p = &rgba[((size_t)y * w + x) * 4]; line[x * 3] = p[2]; line[x * 3 + 1] = p[1]; line[x * 3 + 2] = p[0]; } fwrite(line.data(), row, 1, f); }
    fclose(f);
}
// Mean absolute difference over the red, green and blue of every pixel of a rectangle (0..255).
static double Diff(const std::vector<unsigned char>& a, const std::vector<unsigned char>& b, UINT w, UINT x0, UINT y0, UINT x1, UINT y1)
{
    double sum = 0; for (UINT y = y0; y < y1; ++y) for (UINT x = x0; x < x1; ++x) { const unsigned char* p = &a[((size_t)y * w + x) * 4]; const unsigned char* q = &b[((size_t)y * w + x) * 4]; sum += abs(p[0] - q[0]) + abs(p[1] - q[1]) + abs(p[2] - q[2]); }
    return sum / (3.0 * (x1 - x0) * (y1 - y0));
}
static int g_oob = 0;
static void PresentMarker(int phase, unsigned long long tag, unsigned long long presentId, bool)
{
    if (g_oob == 1 || g_oob >= 3) f4reflex::MarkAsync(phase ? f4reflex::OutOfBandPresentEnd : f4reflex::OutOfBandPresentStart, tag, presentId);
    else if (g_oob == 2) f4reflex::MarkAsync(phase ? f4reflex::PresentEnd : f4reflex::PresentStart, tag, presentId);
}
static LRESULT CALLBACK WndProc(HWND w, UINT m, WPARAM a, LPARAM b) { if (m == WM_CLOSE) { PostQuitMessage(0); return 0; } return DefWindowProcA(w, m, a, b); }

int main(int argc, char** argv)
{
    int fg = 2, hud = 1, uir = 0; UINT sync = 0, W = 1920, H = 1080; double seconds = 10, fps = 60, spinMs = 0; std::string shots; double ceiling = 0, fps2 = 0; int reflex = -1, rlimit = 0, capAt = 0, rmark = 0, gpuRepeat = 1, frameStart = 1; double slack = 0;
    for (int i = 1; i + 1 < argc; i += 2) { std::string k = argv[i]; const char* v = argv[i + 1];
        if (k == "-fg") fg = atoi(v); else if (k == "-seconds") seconds = atof(v); else if (k == "-fps") fps = atof(v); else if (k == "-sync") sync = (UINT)atoi(v);
        else if (k == "-w") W = (UINT)atoi(v); else if (k == "-h") H = (UINT)atoi(v); else if (k == "-hud") hud = atoi(v); else if (k == "-uir") uir = atoi(v); else if (k == "-shots") shots = v; else if (k == "-spin") spinMs = atof(v); else if (k == "-ceiling") ceiling = atof(v); else if (k == "-fps2") fps2 = atof(v);
        else if (k == "-reflex") reflex = atoi(v); else if (k == "-rlimit") rlimit = atoi(v); else if (k == "-capat") capAt = atoi(v); else if (k == "-oob") g_oob = atoi(v); else if (k == "-rmark") rmark = atoi(v); else if (k == "-slack") slack = atof(v); else if (k == "-fstart") frameStart = atoi(v); else if (k == "-gpu") gpuRepeat = atoi(v) > 0 ? atoi(v) : 1; }
    char exe[MAX_PATH]; GetModuleFileNameA(nullptr, exe, MAX_PATH); std::string dir(exe); dir.erase(dir.find_last_of('\\'));
    fopen_s(&g_log, (dir + "\\fgtest.log").c_str(), "a");
    Say("---- fgtest: -fg %d -seconds %.0f -fps %.0f -sync %u -w %u -h %u -hud %d -uir %d -spin %.1f -reflex %d -rlimit %d -capat %d -oob %d -rmark %d -gpu %d", fg, seconds, fps, sync, W, H, hud, uir, spinMs, reflex, rlimit, capAt, g_oob, rmark, gpuRepeat);
    { DWORD mode = 0, size = sizeof mode; if (RegGetValueA(HKEY_LOCAL_MACHINE, "SYSTEM\\CurrentControlSet\\Control\\GraphicsDrivers", "HwSchMode", RRF_RT_REG_DWORD, nullptr, &mode, &size) == ERROR_SUCCESS) Say("hardware-accelerated GPU scheduling: HwSchMode %lu (%s)", mode, mode == 2 ? "on" : "off"); else Say("hardware-accelerated GPU scheduling: HwSchMode not set in the registry"); }

    ComPtr<IDXGIFactory6> factory; CHECK(CreateDXGIFactory1(IID_PPV_ARGS(&factory)), "factory");
    ComPtr<IDXGIAdapter1> adapter; for (UINT i = 0; ; ++i) { ComPtr<IDXGIAdapter1> a; if (factory->EnumAdapters1(i, &a) == DXGI_ERROR_NOT_FOUND) break; DXGI_ADAPTER_DESC1 d; a->GetDesc1(&d); if (wcsstr(d.Description, L"NVIDIA")) { adapter = a; Say("adapter %u: %ls", i, d.Description); break; } }
    if (!adapter) { Say("FAILED: no adapter whose name contains NVIDIA"); return 1; }
    CHECK(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&g_dev)), "device");
    D3D12_COMMAND_QUEUE_DESC qd = {}; qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT; CHECK(g_dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&g_queue)), "queue");
    CHECK(g_dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&g_fence)), "fence");

    WNDCLASSA wc = {}; wc.lpfnWndProc = WndProc; wc.hInstance = GetModuleHandleA(nullptr); wc.lpszClassName = "f4fgtest"; wc.hCursor = LoadCursor(nullptr, IDC_ARROW); RegisterClassA(&wc);
    HWND hwnd = CreateWindowExA(0, "f4fgtest", "f4fg test", WS_POPUP | WS_VISIBLE, 0, 0, (int)W, (int)H, nullptr, nullptr, wc.hInstance, nullptr);
    BOOL tearing = FALSE; factory->CheckFeatureSupport(DXGI_FEATURE_PRESENT_ALLOW_TEARING, &tearing, sizeof tearing);
    DXGI_SWAP_CHAIN_DESC1 sd = {}; sd.Width = W; sd.Height = H; sd.Format = DXGI_FORMAT_R8G8B8A8_UNORM; sd.SampleDesc.Count = 1; sd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT; sd.BufferCount = 3;
    sd.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD; sd.Flags = tearing ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0;   // as rhi\native's swap chain
    ComPtr<IDXGISwapChain1> sc1; ComPtr<IDXGISwapChain3> swap; CHECK(factory->CreateSwapChainForHwnd(g_queue.Get(), hwnd, &sd, nullptr, nullptr, &sc1), "swap chain"); sc1.As(&swap);
    factory->MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER);
    { ComPtr<IDXGIOutput> out; DXGI_OUTPUT_DESC od; if (SUCCEEDED(swap->GetContainingOutput(&out)) && SUCCEEDED(out->GetDesc(&od))) { DEVMODEW dm = {}; dm.dmSize = sizeof dm; EnumDisplaySettingsW(od.DeviceName, ENUM_CURRENT_SETTINGS, &dm); Say("output %ls: %lux%lu at %lu Hz; tearing allowed %d", od.DeviceName, dm.dmPelsWidth, dm.dmPelsHeight, dm.dmDisplayFrequency, tearing); } }

    // targets: the scene (which is also the HUD-less picture), the HUD alone, the finished picture, depth, motion
    ComPtr<ID3D12Resource> scene, ui, final, depth, motion; const float sky[4] = { 0.35f, 0.5f, 0.7f, 1 }, zero[4] = { 0, 0, 0, 0 };
    D3D12_CLEAR_VALUE cs = {}; cs.Format = DXGI_FORMAT_R8G8B8A8_UNORM; memcpy(cs.Color, sky, sizeof sky); D3D12_CLEAR_VALUE cz = {}; cz.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    D3D12_CLEAR_VALUE cm = {}; cm.Format = DXGI_FORMAT_R16G16_FLOAT; D3D12_CLEAR_VALUE cd = {}; cd.Format = DXGI_FORMAT_D24_UNORM_S8_UINT; cd.DepthStencil.Depth = 1;
    CHECK(Texture(W, H, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, &cs, scene), "scene target");
    CHECK(Texture(W, H, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, &cz, ui), "ui target");
    CHECK(Texture(W, H, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, &cs, final), "final target");
    CHECK(Texture(W, H, DXGI_FORMAT_R16G16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, &cm, motion), "motion target");
    CHECK(Texture(W, H, DXGI_FORMAT_R24G8_TYPELESS, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, &cd, depth), "depth target");
    ComPtr<ID3D12DescriptorHeap> rtvHeap, dsvHeap; D3D12_DESCRIPTOR_HEAP_DESC hd = {}; hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_RTV; hd.NumDescriptors = 4; g_dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&rtvHeap));
    hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_DSV; hd.NumDescriptors = 1; g_dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&dsvHeap));
    UINT rtvStep = g_dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV); D3D12_CPU_DESCRIPTOR_HANDLE rtv[4]; for (int i = 0; i < 4; ++i) { rtv[i] = rtvHeap->GetCPUDescriptorHandleForHeapStart(); rtv[i].ptr += (SIZE_T)i * rtvStep; }
    g_dev->CreateRenderTargetView(scene.Get(), nullptr, rtv[0]); g_dev->CreateRenderTargetView(motion.Get(), nullptr, rtv[1]); g_dev->CreateRenderTargetView(ui.Get(), nullptr, rtv[2]); g_dev->CreateRenderTargetView(final.Get(), nullptr, rtv[3]);
    D3D12_DEPTH_STENCIL_VIEW_DESC dv = {}; dv.Format = DXGI_FORMAT_D24_UNORM_S8_UINT; dv.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2D; D3D12_CPU_DESCRIPTOR_HANDLE dsv = dsvHeap->GetCPUDescriptorHandleForHeapStart(); g_dev->CreateDepthStencilView(depth.Get(), &dv, dsv);

    // shaders and pipelines
    ComPtr<ID3DBlob> sceneVs, scenePs, uiVs, uiPs, err;
    auto compile = [&](const char* entry, const char* target, ComPtr<ID3DBlob>& out) { HRESULT hr = D3DCompile(kShaders, sizeof kShaders - 1, "fgtest", nullptr, nullptr, entry, target, D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &out, &err); if (FAILED(hr) && err) Say("%s", (const char*)err->GetBufferPointer()); return hr; };
    CHECK(compile("SceneVs", "vs_5_0", sceneVs), "SceneVs"); CHECK(compile("ScenePs", "ps_5_0", scenePs), "ScenePs"); CHECK(compile("UiVs", "vs_5_0", uiVs), "UiVs"); CHECK(compile("UiPs", "ps_5_0", uiPs), "UiPs");
    D3D12_ROOT_PARAMETER rp = {}; rp.ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; rp.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    D3D12_ROOT_SIGNATURE_DESC rsd = {}; rsd.NumParameters = 1; rsd.pParameters = &rp; rsd.Flags = D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT;
    ComPtr<ID3DBlob> rsBlob; CHECK(D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &rsBlob, &err), "root signature"); ComPtr<ID3D12RootSignature> root; CHECK(g_dev->CreateRootSignature(0, rsBlob->GetBufferPointer(), rsBlob->GetBufferSize(), IID_PPV_ARGS(&root)), "root signature");
    D3D12_INPUT_ELEMENT_DESC sceneIn[] = { { "POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT, 0, 0, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 }, { "NORMAL", 0, DXGI_FORMAT_R32G32B32_FLOAT, 0, 12, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 } };
    D3D12_INPUT_ELEMENT_DESC uiIn[] = { { "POSITION", 0, DXGI_FORMAT_R32G32_FLOAT, 0, 0, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 }, { "COLOR", 0, DXGI_FORMAT_R32G32B32A32_FLOAT, 0, 8, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 } };
    D3D12_GRAPHICS_PIPELINE_STATE_DESC pd = {}; pd.pRootSignature = root.Get(); pd.VS = { sceneVs->GetBufferPointer(), sceneVs->GetBufferSize() }; pd.PS = { scenePs->GetBufferPointer(), scenePs->GetBufferSize() };
    pd.BlendState.RenderTarget[0].RenderTargetWriteMask = 15; pd.BlendState.RenderTarget[1].RenderTargetWriteMask = 15; pd.SampleMask = ~0u; pd.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID; pd.RasterizerState.CullMode = D3D12_CULL_MODE_NONE; pd.RasterizerState.DepthClipEnable = TRUE;
    pd.DepthStencilState.DepthEnable = TRUE; pd.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL; pd.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_LESS_EQUAL; pd.InputLayout = { sceneIn, 2 };
    pd.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE; pd.NumRenderTargets = 2; pd.RTVFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM; pd.RTVFormats[1] = DXGI_FORMAT_R16G16_FLOAT; pd.DSVFormat = DXGI_FORMAT_D24_UNORM_S8_UINT; pd.SampleDesc.Count = 1;
    ComPtr<ID3D12PipelineState> scenePso, uiPso; CHECK(g_dev->CreateGraphicsPipelineState(&pd, IID_PPV_ARGS(&scenePso)), "scene pipeline");
    pd.VS = { uiVs->GetBufferPointer(), uiVs->GetBufferSize() }; pd.PS = { uiPs->GetBufferPointer(), uiPs->GetBufferSize() }; pd.InputLayout = { uiIn, 2 }; pd.DepthStencilState.DepthEnable = FALSE; pd.NumRenderTargets = 1; pd.RTVFormats[1] = DXGI_FORMAT_UNKNOWN; pd.DSVFormat = DXGI_FORMAT_UNKNOWN;
    auto& bt = pd.BlendState.RenderTarget[0]; bt.BlendEnable = TRUE; bt.SrcBlend = D3D12_BLEND_ONE; bt.DestBlend = D3D12_BLEND_INV_SRC_ALPHA; bt.BlendOp = D3D12_BLEND_OP_ADD; bt.SrcBlendAlpha = D3D12_BLEND_ONE; bt.DestBlendAlpha = D3D12_BLEND_INV_SRC_ALPHA; bt.BlendOpAlpha = D3D12_BLEND_OP_ADD;
    CHECK(g_dev->CreateGraphicsPipelineState(&pd, IID_PPV_ARGS(&uiPso)), "ui pipeline");

    // a unit box (36 vertices with normals), per-frame constant and HUD vertex memory for three frames in flight
    float box[36 * 6]; { const float n[6][3] = { { 1, 0, 0 }, { -1, 0, 0 }, { 0, 1, 0 }, { 0, -1, 0 }, { 0, 0, 1 }, { 0, 0, -1 } }; int v = 0;
        for (int f = 0; f < 6; ++f) { float u[3] = { n[f][1], n[f][2], n[f][0] }, w[3] = { n[f][2], n[f][0], n[f][1] }; const int c[6][2] = { { -1, -1 }, { 1, -1 }, { -1, 1 }, { 1, -1 }, { 1, 1 }, { -1, 1 } };
            for (int k = 0; k < 6; ++k, ++v) { for (int a = 0; a < 3; ++a) { box[v * 6 + a] = n[f][a] + c[k][0] * u[a] + c[k][1] * w[a]; box[v * 6 + 3 + a] = n[f][a]; } } } }
    ComPtr<ID3D12Resource> boxVb; void* p = nullptr; CHECK(UploadBuffer(sizeof box, boxVb, &p), "box"); memcpy(p, box, sizeof box);
    D3D12_VERTEX_BUFFER_VIEW boxView = { boxVb->GetGPUVirtualAddress(), sizeof box, 24 };
    struct DrawConstants { M4 world, viewProj, prevWorld, prevViewProj; float tint[4]; float pad[44]; };   // 512 bytes
    const UINT kRing = 3, kUiMax = 6 * 200; ComPtr<ID3D12Resource> cb[kRing], uiVb[kRing]; DrawConstants* cbMap[kRing]; UiVertex* uiMap[kRing]; ComPtr<ID3D12CommandAllocator> alloc[kRing]; UINT64 ringFence[kRing] = {};
    for (UINT i = 0; i < kRing; ++i) { CHECK(UploadBuffer(sizeof(DrawConstants) * kCubes, cb[i], (void**)&cbMap[i]), "constants"); CHECK(UploadBuffer(sizeof(UiVertex) * kUiMax, uiVb[i], (void**)&uiMap[i]), "hud vertices"); CHECK(g_dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&alloc[i])), "allocator"); }
    ComPtr<ID3D12GraphicsCommandList> list; CHECK(g_dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc[0].Get(), nullptr, IID_PPV_ARGS(&list)), "list"); list->Close();

    const bool direct = fg <= 0; if (direct) fg = 1;   // -fg 0: no f4fg thread, the test presents
    std::vector<ComPtr<ID3D12Resource>> backBuffers(sd.BufferCount); for (UINT i = 0; i < sd.BufferCount; ++i) CHECK(swap->GetBuffer(i, IID_PPV_ARGS(&backBuffers[i])), "back buffer");
    if (reflex >= 0) {
        f4reflex::InitDesc rd; rd.device = g_dev.Get(); rd.queue = g_queue.Get(); rd.mode = reflex; rd.limitFps = rlimit ? fps : 0; rd.markersOptimize = rmark != 0; rd.log = SayLine;
        if (!f4reflex::Init(rd)) { Say("FAILED: Reflex (NvAPI) is not available here"); return 4; }
        if (g_oob >= 3) Say("queue declared out of band, type %d: %s", g_oob == 3 ? 1 : 3, f4reflex::NotifyOutOfBandQueue(g_oob == 3 ? 1 : 3) ? "accepted" : "refused");   // 3: present, 4: render and present
    }
    f4fg::InitDesc id; id.presentMarker = reflex >= 0 && g_oob ? PresentMarker : nullptr; id.device = g_dev.Get(); id.queue = g_queue.Get(); id.swapChain = swap.Get(); id.width = W; id.height = H; id.format = sd.Format; id.tearing = tearing != FALSE; id.uiRecomposition = uir != 0; id.log = SayLine;
    std::wstring wdir(dir.begin(), dir.end()); id.ngxDataPath = wdir.c_str(); id.ngxDllPath = wdir.c_str();
    int maxMultiplier = f4fg::Init(id); Say("f4fg::Init -> largest multiplier %d", maxMultiplier);
    if (!maxMultiplier) { Say("FAILED: frame generation is not available here"); return 2; }
    if (fg > maxMultiplier) { Say("multiplier %d asked, %d is the most here", fg, maxMultiplier); fg = maxMultiplier; }
    if (slack > 0) { f4fg::SetSlack(slack); Say("slack %.2f of a slot", slack); }
    f4fg::SetMultiplier(fg); if (ceiling > 0) { f4fg::SetPresentCeiling(ceiling); Say("present ceiling %.0f a second", ceiling); }

    const float fovY = 1.0f, zn = 0.1f, zf = 500.0f; M4 proj = Perspective(fovY, (float)W / (float)H, zn, zf), projInv = Inverse(proj);
    const double step = 1.0 / fps; long frames = (long)(seconds * fps); std::vector<UiVertex> hudVerts; std::vector<unsigned char> shotPrev, shotGen, shotReal, shotCur;
    double diffSum[5] = {}; int diffCount = 0; double start = Now(), spinTotal = 0; HANDLE timer = CreateWaitableTimerExW(nullptr, nullptr, 0x00000002, TIMER_ALL_ACCESS);
    bool quit = false; double nextFrame = 0; std::vector<double> directTimes;
    for (long n = 0; n < frames && !quit; ++n) {
        MSG msg; while (PeekMessageA(&msg, nullptr, 0, 0, PM_REMOVE)) { if (msg.message == WM_QUIT) quit = true; TranslateMessage(&msg); DispatchMessageA(&msg); }
        // the cap: a frame starts no sooner than one step after the last one started; time lost is not made up (a waitable timer, then a short spin)
        auto cap = [&] { if (rlimit && reflex >= 0) return; if (nextFrame < Now()) nextFrame = Now(); for (double due = nextFrame;;) { double left = due - Now(); if (left <= 0) break; if (left > 0.002 && timer) { LARGE_INTEGER d; d.QuadPart = -(LONGLONG)((left - 0.0015) * 1e7); SetWaitableTimer(timer, &d, 0, nullptr, nullptr, FALSE); WaitForSingleObject(timer, 100); } else YieldProcessor(); }
        nextFrame = Now() + ((fps2 > 0 && n >= frames / 2) ? 1.0 / fps2 : step); };   // -fps2: the cap changes half way through
        if (!capAt) cap();
        // the frame as the driver is told of it: the sleep point (and with it the start of the simulation), the input sample, the end of
        // the simulation (after the processor time burnt), submitting, presenting
        if (!direct && frameStart) f4fg::FrameStart(frameStart == 2);
        const unsigned long long tag = f4reflex::BeginFrame();
        { MSG m2; while (PeekMessageA(&m2, nullptr, 0, 0, PM_REMOVE)) { if (m2.message == WM_QUIT) quit = true; TranslateMessage(&m2); DispatchMessageA(&m2); } f4reflex::Mark(f4reflex::InputSample); }
        if (reflex >= 0 && n % 30 == 29) { f4reflex::Poll(); if (n == 149) { f4reflex::Latency skip; f4reflex::GetLatency(&skip, true); f4reflex::SleepMs(true); } }   // the first 150 frames are left out
        if (spinMs > 0) { double until = Now() + spinMs / 1000.0; while (Now() < until) YieldProcessor(); spinTotal += spinMs; }
        f4reflex::Mark(f4reflex::SimulationEnd); f4reflex::Mark(f4reflex::RenderSubmitStart);
        double t = n * step, tPrev = (n > 0 ? n - 1 : 0) * step; UINT r = (UINT)(n % kRing); WaitFor(ringFence[r]);
        Camera cam = CameraAt(t), camPrev = CameraAt(tPrev); M4 viewProj = Mul(cam.view, proj), prevViewProj = Mul(camPrev.view, proj);
        for (int i = 0; i < kCubes; ++i) { DrawConstants& c = cbMap[r][i]; c.world = ObjectAt(i, t); c.prevWorld = ObjectAt(i, tPrev); c.viewProj = viewProj; c.prevViewProj = prevViewProj;
            if (i == 0) { c.tint[0] = 0.45f; c.tint[1] = 0.5f; c.tint[2] = 0.4f; c.tint[3] = 1; } else { c.tint[0] = 0.4f + 0.6f * ((i * 37) % 7) / 6.0f; c.tint[1] = 0.4f + 0.6f * ((i * 53) % 5) / 4.0f; c.tint[2] = 0.4f + 0.6f * ((i * 11) % 3) / 2.0f; c.tint[3] = 0; } }
        float yaw = atan2f(cam.fwd[0], cam.fwd[2]); BuildHud(hudVerts, t, yaw); UINT hudCount = (UINT)std::min<size_t>(hudVerts.size(), kUiMax); memcpy(uiMap[r], hudVerts.data(), hudCount * sizeof(UiVertex));

        alloc[r]->Reset(); list->Reset(alloc[r].Get(), nullptr); ID3D12GraphicsCommandList* l = list.Get();
        const D3D12_RESOURCE_STATES common = D3D12_RESOURCE_STATE_COMMON, rt = D3D12_RESOURCE_STATE_RENDER_TARGET;
        Barrier(l, scene.Get(), common, rt); Barrier(l, motion.Get(), common, rt); Barrier(l, depth.Get(), common, D3D12_RESOURCE_STATE_DEPTH_WRITE); Barrier(l, ui.Get(), common, rt);
        D3D12_VIEWPORT vp = { 0, 0, (float)W, (float)H, 0, 1 }; D3D12_RECT sr = { 0, 0, (LONG)W, (LONG)H }; l->RSSetViewports(1, &vp); l->RSSetScissorRects(1, &sr);
        l->ClearRenderTargetView(rtv[0], sky, 0, nullptr); l->ClearRenderTargetView(rtv[1], zero, 0, nullptr); l->ClearRenderTargetView(rtv[2], zero, 0, nullptr); l->ClearDepthStencilView(dsv, D3D12_CLEAR_FLAG_DEPTH, 1, 0, 0, nullptr);
        l->SetGraphicsRootSignature(root.Get()); l->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        l->OMSetRenderTargets(2, rtv, TRUE, &dsv); l->SetPipelineState(scenePso.Get()); l->IASetVertexBuffers(0, 1, &boxView);
        for (int rep = 0; rep < gpuRepeat; ++rep) for (int i = 0; i < (rep ? 1 : kCubes); ++i) { l->SetGraphicsRootConstantBufferView(0, cb[r]->GetGPUVirtualAddress() + (UINT64)i * sizeof(DrawConstants)); l->DrawInstanced(36, 1, 0, 0); }
        // the finished picture: the scene, then the HUD over it; the HUD also goes into a texture of its own
        Barrier(l, scene.Get(), rt, D3D12_RESOURCE_STATE_COPY_SOURCE); Barrier(l, final.Get(), common, D3D12_RESOURCE_STATE_COPY_DEST); l->CopyResource(final.Get(), scene.Get());
        Barrier(l, final.Get(), D3D12_RESOURCE_STATE_COPY_DEST, rt);
        D3D12_VERTEX_BUFFER_VIEW hv = { uiVb[r]->GetGPUVirtualAddress(), hudCount * (UINT)sizeof(UiVertex), sizeof(UiVertex) }; l->SetPipelineState(uiPso.Get()); l->IASetVertexBuffers(0, 1, &hv);
        if (hud >= 0) { l->OMSetRenderTargets(1, &rtv[3], FALSE, nullptr); l->DrawInstanced(hudCount, 1, 0, 0); l->OMSetRenderTargets(1, &rtv[2], FALSE, nullptr); l->DrawInstanced(hudCount, 1, 0, 0); }
        if (direct) { ID3D12Resource* bb = backBuffers[swap->GetCurrentBackBufferIndex()].Get(); Barrier(l, final.Get(), rt, D3D12_RESOURCE_STATE_COPY_SOURCE); Barrier(l, bb, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_COPY_DEST);
            l->CopyResource(bb, final.Get()); Barrier(l, bb, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PRESENT); Barrier(l, final.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, rt); }
        Barrier(l, scene.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, common); Barrier(l, final.Get(), rt, common); Barrier(l, motion.Get(), rt, common); Barrier(l, depth.Get(), D3D12_RESOURCE_STATE_DEPTH_WRITE, common); Barrier(l, ui.Get(), rt, common);
        ringFence[r] = Submit(l);
        f4reflex::Mark(f4reflex::RenderSubmitEnd);
        if (capAt) cap();
        if (direct) {
            f4reflex::Mark(f4reflex::PresentStart); HRESULT ph = swap->Present(sync, (!sync && tearing) ? DXGI_PRESENT_ALLOW_TEARING : 0); f4reflex::Mark(f4reflex::PresentEnd);
            directTimes.push_back(Now()); if (FAILED(ph)) { Say("FAILED Present: 0x%08lx", ph); break; } continue;
        }

        f4fg::Frame f; f.final = { final.Get(), common }; f.depth = { depth.Get(), common }; f.motion = { motion.Get(), common };
        if (hud == 1) { f.hudless = { scene.Get(), common }; f.ui = { ui.Get(), common }; }
        f4fg::Constants& k = f.constants; memcpy(k.viewToClip, proj.m, 64); memcpy(k.clipToView, projInv.m, 64);
        M4 toPrev = Mul(Inverse(viewProj), prevViewProj), fromPrev = Inverse(toPrev); memcpy(k.clipToPrevClip, toPrev.m, 64); memcpy(k.prevClipToClip, fromPrev.m, 64);
        for (int i = 0; i < 3; ++i) { k.cameraPos[i] = cam.pos[i]; k.cameraUp[i] = cam.up[i]; k.cameraRight[i] = cam.right[i]; k.cameraFwd[i] = cam.fwd[i]; }
        k.cameraNear = zn; k.cameraFar = zf; k.cameraFov = fovY; k.cameraAspect = (float)W / (float)H; k.mvecScale[0] = (float)W; k.mvecScale[1] = (float)H; k.depthInverted = false; k.cameraMotionIncluded = true;
        f.reset = n == 0; f.gameFrame = true; f.tag = tag;
        bool shoot = !shots.empty() && n >= 120 && (n % 60 == 0) && diffCount < 5;
        if (!shots.empty() && n >= 119 && (n % 60 == 59)) { f4fg::Flush(); ReadBack(final.Get(), common, W, H, shotPrev); }
        if (g_oob != 2) f4reflex::Mark(f4reflex::PresentStart);
        HRESULT hr = f4fg::Present(f, sync); if (g_oob != 2) f4reflex::Mark(f4reflex::PresentEnd); if (FAILED(hr)) { Say("FAILED Present: 0x%08lx", hr); break; }
        if (shoot && !shotPrev.empty()) {
            f4fg::Flush(); ID3D12Resource* gen = nullptr; ID3D12Resource* real = nullptr; f4fg::DebugLast(&gen, &real);
            ReadBack(final.Get(), common, W, H, shotCur); ReadBack(real, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, W, H, shotReal); if (fg > 1) ReadBack(gen, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, W, H, shotGen); else shotGen = shotCur;
            double d[5] = { Diff(shotPrev, shotCur, W, 0, 0, W, H), Diff(shotGen, shotPrev, W, 0, 0, W, H), Diff(shotGen, shotCur, W, 0, 0, W, H), Diff(shotReal, shotCur, W, 0, 0, W, H),
                            Diff(shotGen, shotCur, W, 60 * W / 1920, 960 * H / 1080, 460 * W / 1920, 986 * H / 1080) };   // last: the static part of the HUD panel
            Say("frame %ld, mean difference of 255: previous-current %.3f, generated-previous %.3f, generated-current %.3f, rendered copy-current %.3f, generated-current over the static HUD panel %.3f", n, d[0], d[1], d[2], d[3], d[4]);
            for (int i = 0; i < 5; ++i) diffSum[i] += d[i];
            if (diffCount == 0) { SaveBmp(shots + "\\fg_a_previous.bmp", shotPrev, W, H); SaveBmp(shots + "\\fg_b_generated.bmp", shotGen, W, H); SaveBmp(shots + "\\fg_c_current.bmp", shotCur, W, H); }
            ++diffCount;
        }
    }
    double hostSeconds = Now() - start; f4fg::Flush();
    f4fg::Stats st; f4fg::GetStats(&st); std::vector<double> times(8192); std::vector<unsigned char> gen(8192); unsigned count = f4fg::PresentTimes(times.data(), gen.data(), 8192);
    if (direct) { count = (unsigned)std::min<size_t>(directTimes.size(), 8192); std::copy(directTimes.end() - count, directTimes.end(), times.begin()); std::fill(gen.begin(), gen.end(), (unsigned char)0); st.hostFrames = directTimes.size(); st.presents = directTimes.size(); }
    // the first second (pipelines, the feature's first frames) is left out of the pacing figures
    unsigned from = 0; while (from < count && times[from] < times[0] + 1.0) ++from;
    std::vector<double> gaps, afterGen, afterReal; for (unsigned i = from + 1; i < count; ++i) { double g = (times[i] - times[i - 1]) * 1000.0; if (g > 100) continue;   // a read-back pause
        gaps.push_back(g); (gen[i - 1] ? afterGen : afterReal).push_back(g); }
    auto mean = [](const std::vector<double>& v) { double s = 0; for (double x : v) s += x; return v.empty() ? 0 : s / v.size(); };
    auto pct = [](std::vector<double> v, double q) { if (v.empty()) return 0.0; std::sort(v.begin(), v.end()); return v[(size_t)(q * (v.size() - 1))]; };
    auto dev = [&](const std::vector<double>& v) { double m = mean(v), s = 0; for (double x : v) s += (x - m) * (x - m); return v.empty() ? 0 : sqrt(s / v.size()); };
    Say("host: %llu frames in %.2f s = %.1f rendered frames a second (cap %.0f); in f4fg::Present on the host thread %.3f ms working and %.3f ms held back, %.3f ms waited at the frame start; own interval %.2f ms, the card's frame %.2f ms; multiplier at the end %d", st.hostFrames, hostSeconds, st.hostFrames / hostSeconds, fps, st.evalCpuMs, st.heldMs, st.startWaitMs, st.hostIntervalMs, st.gpuFrameMs, st.multiplierNow);
    Say("presented: %llu pictures, %llu of them generated; evaluate failures %llu, present failures %llu", st.presents, st.generated, st.evaluateFailed, st.presentFailed);
    if (!gaps.empty()) { double span = 0; for (double g : gaps) span += g; Say("presented rate after the first second: %.1f a second over %zu intervals", gaps.size() * 1000.0 / span, gaps.size());
        Say("interval between presents, ms: mean %.3f, median %.3f, 1%% %.3f, 99%% %.3f, standard deviation %.3f", mean(gaps), pct(gaps, 0.5), pct(gaps, 0.01), pct(gaps, 0.99), dev(gaps));
        Say("  after a generated picture: mean %.3f (deviation %.3f, %zu);  after a rendered picture: mean %.3f (deviation %.3f, %zu)", mean(afterGen), dev(afterGen), afterGen.size(), mean(afterReal), dev(afterReal), afterReal.size()); }
    if (diffCount) Say("pictures, mean of %d samples: previous-current %.3f, generated-previous %.3f, generated-current %.3f, rendered copy-current %.3f, static HUD panel %.3f", diffCount, diffSum[0] / diffCount, diffSum[1] / diffCount, diffSum[2] / diffCount, diffSum[3] / diffCount, diffSum[4] / diffCount);
    Say("f4fg: the rendered picture was presented %.2f ms after the host handed its frame over, the first picture of a frame %.2f ms after, the card had finished them %.2f ms after (last 60 frames; 0 with -fg 0)", st.shownAfterMs, st.firstAfterMs, st.readyAfterMs);
    if (reflex >= 0) {
        f4reflex::Poll(); f4reflex::Latency la; f4reflex::Status rs; const bool have = f4reflex::GetLatency(&la, false); f4reflex::GetStatus(&rs);
        Say("reflex status: low latency %d, sleep called by the program %d, last sleep interval %u us, G-Sync/VRR full screen %d, control panel vsync %d, full-screen flip %d, frame generation multiplier seen by the driver %u; NvAPI failures %llu",
            rs.lowLatency, rs.useGameSleep, rs.sleepIntervalUs, rs.fsVrr, rs.vsyncOn, rs.fullscreenIFlip, rs.fgMultiplier, f4reflex::Failures());
        if (!rs.fsVrr || !rs.fullscreenIFlip) Say("DISTURBED: at the end the window was not the foreground full-screen one (another program came to the front?); this run's figures are not comparable");
        if (!have) Say("reflex latency: the driver returned no frame reports");
        else { Say("reflex latency over %u frames, ms: PC latency (simulation start to the end of the work on the card) %.2f (largest %.2f), from the input sample %.2f; game part %.2f, render part %.2f", la.frames, la.pcMs, la.pcMaxMs, la.inputMs, la.gameMs, la.renderMs);
               Say("  simulation %.2f, submit %.2f, present call %.2f, driver %.2f, system queue %.2f, card %.2f (active %.2f), frame time %.2f, frame generation time %.2f; time in the sleep point %.2f",
                   la.simMs, la.submitMs, la.presentMs, la.driverMs, la.queueMs, la.gpuMs, la.gpuActiveMs, la.frameMs, la.aiMs, f4reflex::SleepMs(false));
               if (direct) Say("LATENCY, ms: %.2f from the start of the simulation to the end of the frame's work on the card (the test presents itself)", la.pcMs);
               else Say("LATENCY, ms: %.2f from the start of the simulation to the rendered picture's own Present = %.2f to the present start marker + %.2f in f4fg (to the frame's first picture: %.2f)", la.toPresentMs + st.shownAfterMs, la.toPresentMs, st.shownAfterMs, la.toPresentMs + st.firstAfterMs); }
        f4reflex::Shutdown();
    }
    WaitFor(g_fenceValue); f4fg::Shutdown(); DestroyWindow(hwnd); if (g_log) fclose(g_log);
    return st.presentFailed || st.evaluateFailed ? 3 : 0;
}
