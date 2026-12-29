// Frame generation on NGX DLSS-FG, Direct3D 12. Interface and reasoning: f4fg.h, docs\port\frame_generation.md.
//
// Threads: the host's rendering thread calls Present (records one list: the NGX evaluates, or a plain copy when no
// frame is generated). The presenting thread owns IDXGISwapChain::Present: per job it copies each picture into the
// current back buffer and presents it, generated pictures first, then the rendered one, spaced over the host's frame
// interval. Two sets of output textures alternate, and the host is held back while two jobs are unfinished, so a set
// is never written while it is still being shown.
#include "f4fg.h"
#include <windows.h>
#include <wrl/client.h>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdarg>
#include <cstdio>
#include <deque>
#include <mutex>
#include <thread>
#include <vector>
#include "../submit_thread.h"
#include "nvsdk_ngx.h"
#include "nvsdk_ngx_helpers_dlssg_d3d.h"

using Microsoft::WRL::ComPtr;

namespace f4fg {
namespace {

const int kMaxGenerated = 5;   // 6x is the largest multiplier the SDK names (310.6.0)
const int kSets = 2;
const D3D12_RESOURCE_STATES kRead = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;   // what the guide asks of every input
const D3D12_RESOURCE_STATES kWrite = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;           // and of every output

struct Job { int set; UINT64 fence; int generated; double interval; UINT sync; unsigned long long tag; double handed; double submitted; };

struct Ring {   // command allocators picked by fence value, so a reset never waits for the card unless all are in flight
    ComPtr<ID3D12CommandAllocator> a[4]; UINT64 fence[4] = {}; int made = 0, now = -1;
};

struct State {
    InitDesc d; bool up = false, ownNgx = false;
    ComPtr<ID3D12Device> device; ComPtr<ID3D12CommandQueue> queue; ComPtr<IDXGISwapChain3> swap;
    NVSDK_NGX_Parameter* caps = nullptr; NVSDK_NGX_Parameter* params = nullptr; NVSDK_NGX_Handle* feature = nullptr;
    int maxMultiplier = 0; std::atomic<int> multiplier{ 1 }; std::atomic<double> ceiling{ 0 }, slack{ 0.5 }; int chosen = 1;
    UINT renderW = 0, renderH = 0;
    ComPtr<ID3D12Resource> interp[kSets][kMaxGenerated], real[kSets]; std::vector<ComPtr<ID3D12Resource>> buffers;
    ComPtr<ID3D12Fence> fence; UINT64 fenceValue = 0; std::mutex submitLock;   // Execute + Signal as one step, from either thread
    Ring hostRing, presentRing; ComPtr<ID3D12GraphicsCommandList> hostList, presentList;
    // host thread
    unsigned long long hostFrames = 0; double lastHostTime = 0, interval = 0, lastHeld = 0, heldSum = 0, heldMs = 0; bool needReset = true; UINT64 lastEval = 0;
    double evalMsSum = 0, evalMs = 0; int evalMsCount = 0;
    // presenting thread
    std::thread thread; std::mutex lock; std::condition_variable wake, done; std::deque<Job> jobs; int unfinished = 0; bool quit = false;
    double lastPresentTime = 0; bool trim = false; int lastGenerated = 0; std::atomic<HRESULT> presentResult{ S_OK };
    std::atomic<unsigned long long> presents{ 0 }, generated{ 0 }, evaluateFailed{ 0 }, presentFailed{ 0 };
    std::mutex timesLock; std::vector<double> times; std::vector<unsigned char> timesGenerated; int lastSet = 0;
    HANDLE timer = nullptr, hostTimer = nullptr;
    std::atomic<double> gpuBusy{ 0 }, softHeld{ 0 }; std::atomic<UINT64> lastJobFence{ 0 }, prevJobFence{ 0 }; std::atomic<double> lastDone{ 0 }; double startWaitSum = 0, startWaitMs = 0;
    std::mutex delayLock; double shownSum = 0, firstSum = 0, readySum = 0, shownMs = 0, firstMs = 0, readyMs = 0; int delayCount = 0; unsigned long long presentId = 0;
};
// On the heap and never destroyed: at process exit the presenting thread is gone without having been joined, and the
// destructor of a joinable std::thread (run with the module's static objects) ends the process through std::terminate.
State& s = *new State;

void Log(const char* format, ...)
{
    if (!s.d.log) return;
    char line[1024]; va_list a; va_start(a, format); vsnprintf(line, sizeof line, format, a); va_end(a); s.d.log(line);
}
void LogResource(const char* name, ID3D12Resource* resource)
{
    if (!resource) { Log("fg: input %s: null", name); return; }
    const D3D12_RESOURCE_DESC d = resource->GetDesc();
    Log("fg: input %s: %llu x %u, dimension %d, format %d, array/depth %u, mips %u, sample %u/%u, layout %d, flags 0x%x",
        name, (unsigned long long)d.Width, d.Height, (int)d.Dimension, (int)d.Format, d.DepthOrArraySize, d.MipLevels,
        d.SampleDesc.Count, d.SampleDesc.Quality, (int)d.Layout, (unsigned)d.Flags);
}
double Now() { static LARGE_INTEGER f = {}; if (!f.QuadPart) QueryPerformanceFrequency(&f); LARGE_INTEGER c; QueryPerformanceCounter(&c); return (double)c.QuadPart / (double)f.QuadPart; }
void SleepUntil(double t, HANDLE timer)
{
    for (;;) {
        double left = t - Now(); if (left <= 0) return;
        if (left > 0.0015 && timer) { LARGE_INTEGER due; due.QuadPart = -(LONGLONG)((left - 0.001) * 1e7); SetWaitableTimer(timer, &due, 0, nullptr, nullptr, FALSE); WaitForSingleObject(timer, 100); }
        else YieldProcessor();
    }
}
void WaitFence(UINT64 value)
{
    if (s.fence->GetCompletedValue() >= value) return;
    HANDLE e = CreateEventA(nullptr, FALSE, FALSE, nullptr); if (!e) return;
    if (SUCCEEDED(s.fence->SetEventOnCompletion(value, e))) WaitForSingleObject(e, 5000);
    CloseHandle(e);
}
bool Begin(Ring& ring, ComPtr<ID3D12GraphicsCommandList>& list)
{
    UINT64 finished = s.fence->GetCompletedValue(); int pick = -1;
    for (int i = 0; i < ring.made && pick < 0; ++i) if (ring.fence[i] <= finished) pick = i;
    if (pick < 0 && ring.made < 4 && SUCCEEDED(s.device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&ring.a[ring.made])))) pick = ring.made++;
    if (pick < 0) { if (!ring.made) return false; pick = 0; for (int i = 1; i < ring.made; ++i) if (ring.fence[i] < ring.fence[pick]) pick = i; WaitFence(ring.fence[pick]); }
    ring.now = pick; ring.fence[pick] = ~0ull;
    if (FAILED(ring.a[pick]->Reset())) return false;
    if (!list) return SUCCEEDED(s.device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, ring.a[pick].Get(), nullptr, IID_PPV_ARGS(&list)));
    return SUCCEEDED(list->Reset(ring.a[pick].Get(), nullptr));
}
UINT64 Run(Ring& ring, ID3D12GraphicsCommandList* list)
{
    if (FAILED(list->Close())) { Log("fg: list Close failed"); if (ring.now >= 0) ring.fence[ring.now] = 0; return 0; }
    std::lock_guard<std::mutex> hold(s.submitLock);
    ID3D12CommandList* lists[] = { list }; subq::Flush(); s.queue->ExecuteCommandLists(1, lists);
    UINT64 v = ++s.fenceValue; s.queue->Signal(s.fence.Get(), v); if (ring.now >= 0) ring.fence[ring.now] = v; return v;
}
void Move(ID3D12GraphicsCommandList* list, ID3D12Resource* r, D3D12_RESOURCE_STATES from, D3D12_RESOURCE_STATES to)
{
    if (!r || from == to) return;
    D3D12_RESOURCE_BARRIER b = {}; b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION; b.Transition.pResource = r; b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    b.Transition.StateBefore = from; b.Transition.StateAfter = to; list->ResourceBarrier(1, &b);
}

bool MakeTextures()
{
    D3D12_HEAP_PROPERTIES heap = {}; heap.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC t = {}; t.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D; t.Width = s.d.width; t.Height = s.d.height; t.DepthOrArraySize = 1; t.MipLevels = 1;
    t.Format = s.d.format; t.SampleDesc.Count = 1; t.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    int perSet = s.maxMultiplier > 1 ? s.maxMultiplier - 1 : 1;
    for (int k = 0; k < kSets; ++k) {
        for (int i = 0; i < kMaxGenerated; ++i) { s.interp[k][i].Reset();
            if (i < perSet && FAILED(s.device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &t, kWrite, nullptr, IID_PPV_ARGS(&s.interp[k][i])))) return false; }
        s.real[k].Reset(); if (FAILED(s.device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &t, kWrite, nullptr, IID_PPV_ARGS(&s.real[k])))) return false;
    }
    DXGI_SWAP_CHAIN_DESC1 sd; if (FAILED(s.swap->GetDesc1(&sd))) return false;
    s.buffers.clear(); s.buffers.resize(sd.BufferCount);
    for (UINT i = 0; i < sd.BufferCount; ++i) if (FAILED(s.swap->GetBuffer(i, IID_PPV_ARGS(&s.buffers[i])))) return false;
    return true;
}
bool MakeFeature()
{
    if (s.feature) { WaitFence(s.lastEval); NVSDK_NGX_D3D12_ReleaseFeature(s.feature); s.feature = nullptr; }
    if (s.maxMultiplier < 2) return false;
    NVSDK_NGX_DLSSG_Create_Params c = {}; c.Width = s.d.width; c.Height = s.d.height; c.NativeBackbufferFormat = (unsigned)s.d.format;
    c.RenderWidth = s.renderW; c.RenderHeight = s.renderH; c.DynamicResolutionScaling = false;
    NVSDK_NGX_Parameter_SetUI(s.params, NVSDK_NGX_DLSSG_Parameter_UserInterfaceRecompositionEnabled, s.d.uiRecomposition ? 1u : 0u);
    if (!Begin(s.hostRing, s.hostList)) { Log("fg: no command list for the feature"); return false; }
    NVSDK_NGX_Result r = NGX_D3D12_CREATE_DLSSG(s.hostList.Get(), 1, 1, &s.feature, s.params, &c);
    UINT64 v = Run(s.hostRing, s.hostList.Get()); WaitFence(v);
    Log("fg: DLSS-FG feature %ux%u (render %ux%u), format %d, UI recomposition %d: 0x%08x", s.d.width, s.d.height, s.renderW, s.renderH, (int)s.d.format, s.d.uiRecomposition ? 1 : 0, (unsigned)r);
    if (NVSDK_NGX_FAILED(r)) { s.feature = nullptr; return false; }
    s.needReset = true; return true;
}

void PresentOne(ID3D12Resource* picture, UINT sync, bool generatedFrame, unsigned long long tag)
{
    ID3D12Resource* target = s.buffers[s.swap->GetCurrentBackBufferIndex()].Get();
    if (!Begin(s.presentRing, s.presentList)) { ++s.presentFailed; return; }
    ID3D12GraphicsCommandList* l = s.presentList.Get();
    Move(l, picture, kWrite, D3D12_RESOURCE_STATE_COPY_SOURCE); Move(l, target, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_COPY_DEST);
    l->CopyResource(target, picture);
    Move(l, picture, D3D12_RESOURCE_STATE_COPY_SOURCE, kWrite); Move(l, target, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PRESENT);
    Run(s.presentRing, l);
    const unsigned long long id = ++s.presentId;
    if (s.d.presentMarker) s.d.presentMarker(0, tag, id, generatedFrame);
    HRESULT hr = s.swap->Present(sync, (!sync && s.d.tearing) ? DXGI_PRESENT_ALLOW_TEARING : 0);
    if (s.d.presentMarker) s.d.presentMarker(1, tag, id, generatedFrame);
    double t = Now(); s.lastPresentTime = t;
    if (FAILED(hr)) { ++s.presentFailed; s.presentResult = hr; }
    ++s.presents; if (generatedFrame) ++s.generated;
    std::lock_guard<std::mutex> hold(s.timesLock);
    if (s.times.size() >= 8192) { s.times.erase(s.times.begin(), s.times.begin() + 4096); s.timesGenerated.erase(s.timesGenerated.begin(), s.timesGenerated.begin() + 4096); }
    s.times.push_back(t); s.timesGenerated.push_back(generatedFrame ? 1 : 0);
}
void PresentThread()
{
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
    for (;;) {
        Job j;
        { std::unique_lock<std::mutex> hold(s.lock); s.wake.wait(hold, [] { return s.quit || !s.jobs.empty(); }); if (s.jobs.empty()) return; j = s.jobs.front(); s.jobs.pop_front(); }
        // The card's own time for this frame: from its start (the list reaching the queue, or the frame before it ending) to
        // its end. Known when the end was waited for here; when it had already ended, the time since its start is only an
        // upper bound, and is taken when it is below the figure so far (or there is none yet).
        { const bool waited = s.fence->GetCompletedValue() < j.fence; WaitFence(j.fence); const double done = Now(), was = s.gpuBusy.load();
          const double before = s.lastDone.load(), busy = done - (j.submitted > before ? j.submitted : before);
          if (waited) s.gpuBusy = was <= 0 ? busy : was + (busy - was) * 0.2; else if (was <= 0 || busy < was) s.gpuBusy = busy;
          s.lastDone = done; std::lock_guard<std::mutex> hold(s.delayLock); s.readySum += done - j.handed; }
        // One rule for every picture: not before one slot after the picture shown last (a slot is the host's own frame
        // interval divided by the pictures per frame). A picture that is ready late is shown at once and the ones
        // after it keep their distance from it. Being late is never made up by showing pictures closer together,
        // with two exceptions that keep the delay from growing for good: when the next job is already waiting the
        // slot is cut by 15%, and when a job had to be held for more than half a slot, or the fraction SetSlack names (it is early: delay left over
        // from an earlier hitch) by 5%. When Present itself blocks (vertical sync, a driver frame limit) the slots are
        // shorter than the blocking and the blocking sets the pace; the host is then held back in f4fg::Present.
        double slot = j.interval / (j.generated + 1); bool behind;
        { std::lock_guard<std::mutex> hold(s.lock); behind = !s.jobs.empty(); }
        if (behind) slot *= 0.85; else if (s.trim) slot *= 0.95;
        s.trim = false;
        for (int i = 0; i <= j.generated; ++i) {
            if (s.lastPresentTime > 0 && (j.generated || s.lastGenerated)) { double due = s.lastPresentTime + slot, now = Now(); if (due > now && due - now < 2 * slot) { if (i == 0 && due - now > s.slack.load() * slot) s.trim = true; SleepUntil(due, s.timer); } }
            if (i < j.generated) PresentOne(s.interp[j.set][i].Get(), j.sync, true, j.tag); else PresentOne(s.real[j.set].Get(), j.sync, false, j.tag);
            if (i == 0 || i == j.generated) { std::lock_guard<std::mutex> hold(s.delayLock); const double after = s.lastPresentTime - j.handed; if (i == 0) s.firstSum += after; if (i == j.generated) { s.shownSum += after; if (++s.delayCount >= 60) { s.shownMs = s.shownSum * 1000.0 / s.delayCount; s.firstMs = s.firstSum * 1000.0 / s.delayCount; s.readyMs = s.readySum * 1000.0 / s.delayCount; s.shownSum = s.firstSum = s.readySum = 0; s.delayCount = 0; } } }
        }
        s.lastGenerated = j.generated;
        { std::lock_guard<std::mutex> hold(s.lock); --s.unfinished; s.lastSet = j.set; }
        s.done.notify_all();
    }
}

}   // namespace

int Init(const InitDesc& desc)
{
    if (s.up) return s.maxMultiplier;
    s.d = desc; s.device = desc.device; s.queue = desc.queue; s.swap = desc.swapChain;
    if (!s.device || !s.queue || !s.swap || !desc.width || !desc.height) { Log("fg: device, queue, swap chain and size are needed"); return 0; }
    s.renderW = desc.renderWidth ? desc.renderWidth : desc.width; s.renderH = desc.renderHeight ? desc.renderHeight : desc.height;
    if (FAILED(s.device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&s.fence)))) return 0;
    s.timer = CreateWaitableTimerExW(nullptr, nullptr, 0x00000002 /* CREATE_WAITABLE_TIMER_HIGH_RESOLUTION */, TIMER_ALL_ACCESS);
    if (!s.timer) s.timer = CreateWaitableTimerW(nullptr, TRUE, nullptr);
    s.hostTimer = CreateWaitableTimerExW(nullptr, nullptr, 0x00000002, TIMER_ALL_ACCESS); if (!s.hostTimer) s.hostTimer = CreateWaitableTimerW(nullptr, TRUE, nullptr);
    NVSDK_NGX_Result r;
    if (!desc.ngxReady) {
        NVSDK_NGX_FeatureCommonInfo info = {}; const wchar_t* paths[1] = { desc.ngxDllPath };
        if (desc.ngxDllPath) { info.PathListInfo.Path = paths; info.PathListInfo.Length = 1; }
        // A project id of the form the driver checks for custom engines (guide, "Project ID"); the same one f4rhi.cpp uses for DLSS.
        r = NVSDK_NGX_D3D12_Init_with_ProjectID("7d1c2b7e-6a54-4e0f-9b0e-f4a1c0de0001", NVSDK_NGX_ENGINE_TYPE_CUSTOM, "0.1", desc.ngxDataPath ? desc.ngxDataPath : L".", s.device.Get(), &info, NVSDK_NGX_Version_API);
        if (NVSDK_NGX_FAILED(r)) { Log("fg: NGX did not initialise, 0x%08x", (unsigned)r); return 0; }
        s.ownNgx = true;
    }
    if (NVSDK_NGX_FAILED(r = NVSDK_NGX_D3D12_GetCapabilityParameters(&s.caps)) || !s.caps) { Log("fg: no NGX capability parameters, 0x%08x", (unsigned)r); return 0; }
    int available = 0, needsDriver = 0, initResult = 0; unsigned int major = 0, minor = 0, multiMax = 0;
    s.caps->Get(NVSDK_NGX_Parameter_FrameGeneration_Available, &available); s.caps->Get(NVSDK_NGX_Parameter_FrameGeneration_NeedsUpdatedDriver, &needsDriver);
    s.caps->Get(NVSDK_NGX_Parameter_FrameGeneration_FeatureInitResult, &initResult);
    s.caps->Get(NVSDK_NGX_Parameter_FrameGeneration_MinDriverVersionMajor, &major); s.caps->Get(NVSDK_NGX_Parameter_FrameGeneration_MinDriverVersionMinor, &minor);
    s.caps->Get(NVSDK_NGX_DLSSG_Parameter_MultiFrameCountMax, &multiMax);
    Log("fg: DLSS-FG available %d (init result 0x%08x, needs newer driver %d, minimum driver %u.%u), most generated frames per rendered one %u", available, (unsigned)initResult, needsDriver, major, minor, multiMax);
    if (!available) return 0;
    if (multiMax < 1) multiMax = 1; if (multiMax > (unsigned)kMaxGenerated) multiMax = kMaxGenerated;
    s.maxMultiplier = (int)multiMax + 1;
    if (NVSDK_NGX_FAILED(r = NVSDK_NGX_D3D12_AllocateParameters(&s.params)) || !s.params) { Log("fg: no parameter map, 0x%08x", (unsigned)r); s.maxMultiplier = 0; return 0; }
    if (!MakeTextures()) { Log("fg: textures not created"); s.maxMultiplier = 0; return 0; }
    if (!MakeFeature()) { s.maxMultiplier = 0; return 0; }
    s.quit = false; s.thread = std::thread(PresentThread); s.up = true;
    return s.maxMultiplier;
}

void Flush()
{
    if (!s.up) return;
    std::unique_lock<std::mutex> hold(s.lock); s.done.wait(hold, [] { return s.unfinished == 0; });
    hold.unlock(); WaitFence(s.fenceValue);
}

void Shutdown()
{
    if (s.up) {
        Flush();
        { std::lock_guard<std::mutex> hold(s.lock); s.quit = true; } s.wake.notify_all(); if (s.thread.joinable()) s.thread.join();
    }
    if (s.feature) { NVSDK_NGX_D3D12_ReleaseFeature(s.feature); s.feature = nullptr; }
    if (s.params) { NVSDK_NGX_D3D12_DestroyParameters(s.params); s.params = nullptr; }
    if (s.caps) { NVSDK_NGX_D3D12_DestroyParameters(s.caps); s.caps = nullptr; }
    if (s.ownNgx) { NVSDK_NGX_D3D12_Shutdown1(s.device.Get()); s.ownNgx = false; }
    for (auto& set : s.interp) for (auto& t : set) t.Reset(); for (auto& t : s.real) t.Reset(); s.buffers.clear();
    s.hostList.Reset(); s.presentList.Reset(); s.hostRing = Ring(); s.presentRing = Ring();
    if (s.timer) { CloseHandle(s.timer); s.timer = nullptr; } if (s.hostTimer) { CloseHandle(s.hostTimer); s.hostTimer = nullptr; }
    s.fence.Reset(); s.swap.Reset(); s.queue.Reset(); s.device.Reset(); s.up = false; s.maxMultiplier = 0;
}

void SetMultiplier(int multiplier)
{
    if (multiplier < 1) multiplier = 1; if (multiplier > s.maxMultiplier) multiplier = s.maxMultiplier > 0 ? s.maxMultiplier : 1;
    if (s.multiplier.exchange(multiplier) != multiplier) Log("fg: multiplier %d", multiplier);
}

void SetPresentCeiling(double presentsPerSecond) { s.ceiling = presentsPerSecond > 0 ? presentsPerSecond : 0; }

void SetSlack(double fractionOfSlot) { s.slack = fractionOfSlot < 0.05 ? 0.05 : fractionOfSlot > 0.5 ? 0.5 : fractionOfSlot; }

void BeforeResize() { if (!s.up) return; Flush(); s.buffers.clear(); }
bool Resize(UINT width, UINT height, UINT renderWidth, UINT renderHeight)
{
    if (!s.up) return false;
    s.d.width = width; s.d.height = height; s.renderW = renderWidth ? renderWidth : width; s.renderH = renderHeight ? renderHeight : height;
    if (!MakeTextures()) { Log("fg: textures not created after the resize"); return false; }
    return MakeFeature();
}

HRESULT Present(const Frame& f, UINT syncInterval)
{
    if (!s.up || !f.final.texture) return E_FAIL;
    double t = Now();
    // The host's own frame interval: from one call to the next, less the time the last call was held back here (so a
    // presenting thread that cannot keep up does not stretch the interval it paces by, which would never recover).
    if (s.lastHostTime > 0) { double dt = t - s.lastHostTime - s.lastHeld - s.softHeld.exchange(0); if (dt < 0.001) dt = 0.001; if (dt > 0.25 || s.interval <= 0) s.interval = dt > 0.25 ? 0.25 : dt; else s.interval += (dt - s.interval) * 0.1; }
    s.lastHostTime = t;
    { std::unique_lock<std::mutex> hold(s.lock); s.done.wait(hold, [] { return s.unfinished < kSets; }); }   // the set about to be written is no longer shown
    s.lastHeld = Now() - t; s.heldSum += s.lastHeld;
    int set = (int)(s.hostFrames++ % kSets), multiplier = s.multiplier.load();
    // With a ceiling on presents a second (the display's rate, or the driver's limit below it), no more pictures are
    // made per rendered frame than fit under it at the host's own rate: otherwise the host would be held back to
    // ceiling / multiplier rendered frames a second, which costs real frames and latency. Going up needs 8% of room
    // to spare, going down happens once 2% is missing, so the choice does not flip at a boundary.
    double ceiling = s.ceiling.load();
    // The pace pictures are spaced by: the host's own interval, or the card's time for a frame when that is the longer
    // (a host bound by the card is held back, and time held back is not in its interval).
    const double gpuBusy = s.gpuBusy.load(), pace = s.interval > gpuBusy ? s.interval : gpuBusy > 0.25 ? 0.25 : gpuBusy;
    if (ceiling > 0 && multiplier > 1 && pace > 0) {
        double room = ceiling * pace; int now = s.chosen < 1 ? 1 : s.chosen > multiplier ? multiplier : s.chosen;
        if (room >= now + 1.08) now = (int)(room - 0.08); else if (room < now - 0.02) now = (int)(room + 0.02);
        if (now < 1) now = 1; if (now > multiplier) now = multiplier;
        if (now != s.chosen) { static int said = 0; if (said++ < 40) Log("fg: %d picture(s) a rendered frame (frame interval %.2f ms, ceiling %.0f a second)", now, pace * 1000.0, ceiling); s.chosen = now; }
        multiplier = now;
    } else s.chosen = multiplier;
    bool evaluate = multiplier > 1 && s.feature && f.gameFrame && f.depth.texture && f.motion.texture;
    bool reset = f.reset || s.needReset;
    int generatedCount = evaluate && !reset ? multiplier - 1 : 0;
    if (!Begin(s.hostRing, s.hostList)) return E_FAIL;
    ID3D12GraphicsCommandList* l = s.hostList.Get();
    bool realWritten = false; int made = 0;
    if (evaluate) {
        Move(l, f.final.texture, f.final.state, kRead); Move(l, f.depth.texture, f.depth.state, kRead); Move(l, f.motion.texture, f.motion.state, kRead);
        Move(l, f.hudless.texture, f.hudless.state, kRead); Move(l, f.ui.texture, f.ui.state, kRead);
        NVSDK_NGX_DLSSG_Opt_Eval_Params o = {}; const Constants& c = f.constants;
        memcpy(o.cameraViewToClip, c.viewToClip, 64); memcpy(o.clipToCameraView, c.clipToView, 64); memcpy(o.clipToPrevClip, c.clipToPrevClip, 64); memcpy(o.prevClipToClip, c.prevClipToClip, 64);
        for (int i = 0; i < 4; ++i) o.clipToLensClip[i][i] = 1.0f;
        o.jitterOffset[0] = c.jitter[0]; o.jitterOffset[1] = c.jitter[1]; o.mvecScale[0] = c.mvecScale[0]; o.mvecScale[1] = c.mvecScale[1];
        for (int i = 0; i < 3; ++i) { o.cameraPos[i] = c.cameraPos[i]; o.cameraUp[i] = c.cameraUp[i]; o.cameraRight[i] = c.cameraRight[i]; o.cameraFwd[i] = c.cameraFwd[i]; }
        o.cameraNear = c.cameraNear; o.cameraFar = c.cameraFar; o.cameraFOV = c.cameraFov; o.cameraAspectRatio = c.cameraAspect;
        o.colorBuffersHDR = s.d.hdr; o.depthInverted = c.depthInverted; o.cameraMotionIncluded = c.cameraMotionIncluded; o.reset = reset;
        o.notRenderingGameFrames = false; o.orthoProjection = false; o.motionVectorsInvalidValue = 0; o.motionVectorsDilated = false; o.menuDetectionEnabled = false;
        if (f.renderWidth && f.renderHeight) { o.mvecsSubrectSize.Width = f.renderWidth; o.mvecsSubrectSize.Height = f.renderHeight; o.depthSubrectSize.Width = f.renderWidth; o.depthSubrectSize.Height = f.renderHeight; }
        static bool saidInputs = false;
        if (!saidInputs) {
            saidInputs = true;
            Log("fg: first evaluation: reset %d, HDR %d, render subrect %ux%u, source states final/depth/motion %u/%u/%u",
                reset ? 1 : 0, s.d.hdr ? 1 : 0, f.renderWidth, f.renderHeight,
                (unsigned)f.final.state, (unsigned)f.depth.state, (unsigned)f.motion.state);
            LogResource("backbuffer", f.final.texture); LogResource("depth", f.depth.texture); LogResource("motion", f.motion.texture);
            LogResource("HUD-less", f.hudless.texture); LogResource("UI", f.ui.texture);
            Log("fg: camera metadata: near %.9g far %.9g FOV %.9g aspect %.9g, position %.9g %.9g %.9g, up %.9g %.9g %.9g, right %.9g %.9g %.9g, forward %.9g %.9g %.9g",
                c.cameraNear, c.cameraFar, c.cameraFov, c.cameraAspect,
                c.cameraPos[0], c.cameraPos[1], c.cameraPos[2], c.cameraUp[0], c.cameraUp[1], c.cameraUp[2],
                c.cameraRight[0], c.cameraRight[1], c.cameraRight[2], c.cameraFwd[0], c.cameraFwd[1], c.cameraFwd[2]);
            Log("fg: motion/depth metadata: jitter %.9g %.9g, mvecScale %.9g %.9g, depthInverted %d, cameraMotionIncluded %d",
                c.jitter[0], c.jitter[1], c.mvecScale[0], c.mvecScale[1], c.depthInverted ? 1 : 0, c.cameraMotionIncluded ? 1 : 0);
            const char* names[] = { "viewToClip", "clipToView", "clipToPrevClip", "prevClipToClip" };
            const float* matrices[] = { c.viewToClip, c.clipToView, c.clipToPrevClip, c.prevClipToClip };
            for (int m = 0; m < 4; ++m) for (int row = 0; row < 4; ++row) {
                const float* v = matrices[m] + row * 4;
                Log("fg: matrix %s row %d: %.9g %.9g %.9g %.9g", names[m], row, v[0], v[1], v[2], v[3]);
            }
        }
        int calls = generatedCount ? generatedCount : 1;   // a reset frame is still evaluated once: it becomes the history of the next one
        o.multiFrameCount = (unsigned)calls;
        for (int i = 0; i < calls; ++i) {
            NVSDK_NGX_D3D12_DLSSG_Eval_Params e = {}; e.pBackbuffer = f.final.texture; e.pDepth = f.depth.texture; e.pMVecs = f.motion.texture;
            e.pHudless = f.hudless.texture; e.pUI = f.ui.texture; e.pOutputInterpFrame = s.interp[set][i].Get();
            e.pOutputRealFrame = (i == 0 && generatedCount) ? s.real[set].Get() : nullptr;
            o.multiFrameIndex = (unsigned)(i + 1);
            NVSDK_NGX_Result r = NGX_D3D12_EVALUATE_DLSSG(l, s.feature, s.params, &e, &o);
            if (NVSDK_NGX_FAILED(r)) { if (s.evaluateFailed++ < 5) Log("fg: evaluate %d of %d failed, 0x%08x", i + 1, calls, (unsigned)r); break; }
            ++made; if (e.pOutputRealFrame) realWritten = true;
        }
        if (made < calls) { generatedCount = 0; s.needReset = true; } else s.needReset = false;
        Move(l, f.final.texture, kRead, f.final.state); Move(l, f.depth.texture, kRead, f.depth.state); Move(l, f.motion.texture, kRead, f.motion.state);
        Move(l, f.hudless.texture, kRead, f.hudless.state); Move(l, f.ui.texture, kRead, f.ui.state);
    } else s.needReset = true;   // history broken: the next evaluated frame generates nothing
    if (!realWritten) {   // no generated frame: the rendered picture alone goes to the presenting thread
        Move(l, f.final.texture, f.final.state, D3D12_RESOURCE_STATE_COPY_SOURCE); Move(l, s.real[set].Get(), kWrite, D3D12_RESOURCE_STATE_COPY_DEST);
        l->CopyResource(s.real[set].Get(), f.final.texture);
        Move(l, f.final.texture, D3D12_RESOURCE_STATE_COPY_SOURCE, f.final.state); Move(l, s.real[set].Get(), D3D12_RESOURCE_STATE_COPY_DEST, kWrite);
    }
    UINT64 v = Run(s.hostRing, l); if (!v) return E_FAIL;
    if (evaluate) s.lastEval = v;
    s.prevJobFence = s.lastJobFence.load(); s.lastJobFence = v;
    { std::lock_guard<std::mutex> hold(s.lock); s.jobs.push_back({ set, v, generatedCount, pace > 0 ? pace : 1.0 / 60, syncInterval, f.tag, t, Now() }); ++s.unfinished; }
    s.wake.notify_one();
    s.evalMsSum += (Now() - t) * 1000.0; if (++s.evalMsCount >= 60) { s.evalMs = (s.evalMsSum - s.heldSum * 1000.0) / s.evalMsCount; s.heldMs = s.heldSum * 1000.0 / s.evalMsCount; s.startWaitMs = s.startWaitSum * 1000.0 / s.evalMsCount; s.startWaitSum = 0; s.evalMsSum = 0; s.heldSum = 0; s.evalMsCount = 0; }
    return s.presentResult.exchange(S_OK);
}

double FrameStart(bool justInTime)
{
    if (!s.up) return 0;
    const UINT64 before = s.prevJobFence.load(); if (!before || s.fence->GetCompletedValue() >= before) return 0;   // the card keeps up
    const double t = Now();
    { std::unique_lock<std::mutex> hold(s.lock); s.done.wait_for(hold, std::chrono::milliseconds(250), [] { return s.unfinished < kSets; }); }
    // The card is now on the frame handed over last, since about lastDone, and needs gpuBusy for it.
    if (justInTime && s.fence->GetCompletedValue() < s.lastJobFence.load()) { const double due = s.lastDone.load() + s.gpuBusy.load() - s.interval - 0.0015, left = due - Now(); if (left > 0 && left < 0.1) SleepUntil(due, s.hostTimer); }
    const double waited = Now() - t; s.softHeld = s.softHeld.load() + waited; s.startWaitSum += waited;
    return waited * 1000.0;
}

void GetStats(Stats* out)
{
    if (!out) return;
    out->hostFrames = s.hostFrames; out->presents = s.presents; out->generated = s.generated; out->evaluateFailed = s.evaluateFailed; out->presentFailed = s.presentFailed;
    out->hostIntervalMs = s.interval * 1000.0; out->evalCpuMs = s.evalMs; out->heldMs = s.heldMs; out->multiplierNow = s.chosen; out->gpuFrameMs = s.gpuBusy.load() * 1000.0; out->startWaitMs = s.startWaitMs;
    { std::lock_guard<std::mutex> hold(s.delayLock); out->shownAfterMs = s.shownMs; out->firstAfterMs = s.firstMs; out->readyAfterMs = s.readyMs; }
}
unsigned PresentTimes(double* times, unsigned char* generated, unsigned capacity)
{
    std::lock_guard<std::mutex> hold(s.timesLock);
    size_t n = s.times.size() < capacity ? s.times.size() : capacity, from = s.times.size() - n;
    for (size_t i = 0; i < n; ++i) { if (times) times[i] = s.times[from + i]; if (generated) generated[i] = s.timesGenerated[from + i]; }
    return (unsigned)n;
}
void DebugLast(ID3D12Resource** generated, ID3D12Resource** rendered)
{
    if (generated) *generated = s.interp[s.lastSet][0].Get(); if (rendered) *rendered = s.real[s.lastSet].Get();
}

}   // namespace f4fg
