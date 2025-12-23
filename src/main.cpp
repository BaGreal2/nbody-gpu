#define NS_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#define CA_PRIVATE_IMPLEMENTATION
#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>
#include <QuartzCore/QuartzCore.hpp>

#include <SDL.h>
#include <SDL_metal.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

static void die(const char *msg) {
  std::cerr << msg << "\n";
  std::exit(1);
}

static std::string readFile(const char *path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error(std::string("Can't open ") + path);
  return std::string((std::istreambuf_iterator<char>(f)),
                     std::istreambuf_iterator<char>());
}

struct float4 { float x, y, z, w; };

// Must match Metal struct layout exactly
struct Params {
  uint32_t count;
  uint32_t countPadded;
  uint32_t numBlocks;
  uint32_t sampleBlocks;

  float dt;
  float width;
  float height;
  float softening;

  float G;
  float mouseX;
  float mouseY;
  float mouseMass;

  uint32_t mouseDown;
  uint32_t frame;
  uint32_t seed;
  uint32_t pad0;
};

struct RenderParams {
  float res[2];
  float dpiScale;
  float pad;
};

static uint32_t roundUp256(uint32_t n) { return (n + 255u) & ~255u; }

// ----------------------------
// Old init (kept, UNUSED)
// ----------------------------
static void init_particles_random_unused(
    float4* p, float4* v,
    uint32_t N,
    float cx, float cy,
    float radius,
    std::mt19937& rng)
{
  std::uniform_real_distribution<float> ang(0.f, 6.2831853f);
  std::uniform_real_distribution<float> rr(0.f, 1.f);

  for (uint32_t i = 0; i < N; ++i) {
    float a = ang(rng);
    float r = radius * std::sqrt(rr(rng));
    float x = cx + std::cos(a) * r;
    float y = cy + std::sin(a) * r;
    p[i] = {x, y, 1.0f, 0.0f};
    v[i] = {0, 0, 0, 0};
  }
}

// ----------------------------
// New init (USED): galaxy
// Center heavy mass + orbiting disk using circular-orbit rule.
// ----------------------------
static void init_particles_galaxy(
    float4* p, float4* v,
    uint32_t N,
    float cx, float cy,
    float diskRadius,
    float centerMass,
    float particleMass,
    float G,
    float softening,
    std::mt19937& rng)
{
  std::uniform_real_distribution<float> ang(0.f, 6.2831853f);
  std::uniform_real_distribution<float> rr(0.f, 1.f);
  std::normal_distribution<float> jitter(0.f, 0.6f);

  // center mass at index 0
  p[0] = {cx, cy, centerMass, 0.0f};
  v[0] = {0, 0, 0, 0};

  for (uint32_t i = 1; i < N; ++i) {
    float a = ang(rng);

    // more density near center (looks more like a galaxy)
    float u = rr(rng);
    float r = diskRadius * std::pow(u, 0.55f);
    r = std::max(r, 6.0f);

    float x = cx + std::cos(a) * r;
    float y = cy + std::sin(a) * r;

    float dx = x - cx;
    float dy = y - cy;

    // tangent direction
    float tx = -dy;
    float ty = dx;
    float len = std::sqrt(tx*tx + ty*ty) + 1e-6f;
    tx /= len; ty /= len;

    // softened circular-orbit speed approx:
    // dist2 = r^2 + softening
    // v^2 = G*M * r^2 / (dist2^(3/2))
    float dist2 = r*r + softening;
    float dist32 = std::pow(dist2, 1.5f);
    float v2 = (G * centerMass) * (r*r) / (dist32 + 1e-6f);
    float speed = std::sqrt(std::max(v2, 0.0f));

    // tune orbit stability
    speed *= 0.95f;

    // tiny turbulence to avoid perfect rings
    float jx = jitter(rng);
    float jy = jitter(rng);

    p[i] = {x, y, particleMass, 0.0f};
    v[i] = {tx * speed + jx, ty * speed + jy, 0, 0};
  }
}

int main() {
  if (SDL_Init(SDL_INIT_VIDEO) != 0) die(SDL_GetError());

  const int windowW0 = 1280, windowH0 = 720;

  SDL_Window *win = SDL_CreateWindow(
      "N-Body Metal (C++ only)",
      SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED,
      windowW0, windowH0,
      SDL_WINDOW_RESIZABLE | SDL_WINDOW_ALLOW_HIGHDPI | SDL_WINDOW_METAL);

  if (!win) die(SDL_GetError());

  SDL_MetalView mview = SDL_Metal_CreateView(win);
  if (!mview) die("SDL_Metal_CreateView failed");

  void *layerPtr = SDL_Metal_GetLayer(mview);
  if (!layerPtr) die("SDL_Metal_GetLayer failed");

  auto *layer = reinterpret_cast<CA::MetalLayer *>(layerPtr);

  NS::AutoreleasePool *pool = NS::AutoreleasePool::alloc()->init();

  MTL::Device *device = MTL::CreateSystemDefaultDevice();
  if (!device) die("No Metal device");

  int drawableW = 0, drawableH = 0;
  SDL_Metal_GetDrawableSize(win, &drawableW, &drawableH);
  if (drawableW <= 0 || drawableH <= 0) die("SDL_Metal_GetDrawableSize failed");

  layer->setDevice(device);
  layer->setPixelFormat(MTL::PixelFormatBGRA8Unorm);
  layer->setFramebufferOnly(false);
  layer->setDrawableSize(CGSizeMake(drawableW, drawableH));

  MTL::CommandQueue *queue = device->newCommandQueue();
  if (!queue) die("Failed to create command queue");

  // Compile shaders at runtime
  NS::Error *err = nullptr;
  std::string src = readFile("shaders/nbody.metal");
  NS::String *source = NS::String::string(src.c_str(), NS::UTF8StringEncoding);

  MTL::CompileOptions *opts = MTL::CompileOptions::alloc()->init();
  opts->setFastMathEnabled(true);

  MTL::Library *library = device->newLibrary(source, opts, &err);
  opts->release();

  if (!library || err) {
    std::cerr << "Failed to compile shaders/nbody.metal\n";
    if (err) std::cerr << err->localizedDescription()->utf8String() << "\n";
    std::exit(1);
  }

  // Pipelines
  MTL::Function *csFn =
      library->newFunction(NS::String::string("nbody_step", NS::UTF8StringEncoding));
  if (!csFn) die("Compute function not found (nbody_step)");
  MTL::ComputePipelineState *cps = device->newComputePipelineState(csFn, &err);
  if (!cps || err) die("Failed to create compute pipeline");

  MTL::Function *vsFn =
      library->newFunction(NS::String::string("vs_points", NS::UTF8StringEncoding));
  MTL::Function *fsFn =
      library->newFunction(NS::String::string("fs_points", NS::UTF8StringEncoding));
  if (!vsFn || !fsFn) die("Render shaders not found (vs_points/fs_points)");

  MTL::RenderPipelineDescriptor *rpd = MTL::RenderPipelineDescriptor::alloc()->init();
  rpd->setVertexFunction(vsFn);
  rpd->setFragmentFunction(fsFn);

  auto *ca = rpd->colorAttachments()->object(0);
  ca->setPixelFormat(MTL::PixelFormatBGRA8Unorm);

  // Additive blending (glow)
  ca->setBlendingEnabled(true);
  ca->setRgbBlendOperation(MTL::BlendOperationAdd);
  ca->setAlphaBlendOperation(MTL::BlendOperationAdd);
  ca->setSourceRGBBlendFactor(MTL::BlendFactorSourceAlpha);
  ca->setDestinationRGBBlendFactor(MTL::BlendFactorOne);
  ca->setSourceAlphaBlendFactor(MTL::BlendFactorOne);
  ca->setDestinationAlphaBlendFactor(MTL::BlendFactorOneMinusSourceAlpha);

  MTL::RenderPipelineState *rps = device->newRenderPipelineState(rpd, &err);
  if (!rps || err) die("Failed to create render pipeline");

  // -------- Simulation config --------
  const uint32_t N  = 8192u * 16u;           // active particles you simulate/draw
  const uint32_t NP = roundUp256(N);         // padded for shader
  const uint32_t NUM_BLOCKS = NP / 256u;

  // blocks sampled per particle per frame
  const uint32_t SAMPLE_BLOCKS = 128u;

  // physics knobs (also used for galaxy init)
  const float DT        = 1.0f / 120.0f;
  const float SOFTENING = 25.0f;
  const float G         = 80.0f;

  // galaxy knobs
  const float CENTER_MASS   = 9000.0f;
  const float PARTICLE_MASS = 1.0f;
  float diskRadius = 0.35f * (float)std::min(drawableW, drawableH);

  // right-click heavy spawn knobs
  const float SPAWN_MASS = 12000.0f;

  const size_t bytes = sizeof(float4) * NP;

  // Private GPU buffers
  MTL::Buffer *pos[2] = {
      device->newBuffer(bytes, MTL::ResourceStorageModePrivate),
      device->newBuffer(bytes, MTL::ResourceStorageModePrivate),
  };
  MTL::Buffer *vel[2] = {
      device->newBuffer(bytes, MTL::ResourceStorageModePrivate),
      device->newBuffer(bytes, MTL::ResourceStorageModePrivate),
  };
  if (!pos[0] || !pos[1] || !vel[0] || !vel[1]) die("Failed to create private buffers");

  // Staging upload buffers
  MTL::Buffer *posStage =
      device->newBuffer(bytes, MTL::ResourceStorageModeShared);
  MTL::Buffer *velStage =
      device->newBuffer(bytes, MTL::ResourceStorageModeShared);
  if (!posStage || !velStage) die("Failed to create staging buffers");

  // Small staging buffers for right-click spawn (one particle)
  MTL::Buffer *onePos =
      device->newBuffer(sizeof(float4), MTL::ResourceStorageModeShared);
  MTL::Buffer *oneVel =
      device->newBuffer(sizeof(float4), MTL::ResourceStorageModeShared);
  if (!onePos || !oneVel) die("Failed to create spawn staging buffers");

  // Init staging data
  auto *p0 = reinterpret_cast<float4 *>(posStage->contents());
  auto *v0 = reinterpret_cast<float4 *>(velStage->contents());

  for (uint32_t i = 0; i < NP; ++i) {
    p0[i] = {0, 0, 0, 0}; // mass=0 => ignored
    v0[i] = {0, 0, 0, 0};
  }

  std::mt19937 rng(123);

  float cx = drawableW * 0.5f, cy = drawableH * 0.5f;

  // --- Use galaxy init (new) ---
  init_particles_galaxy(p0, v0, N, cx, cy, diskRadius,
                        CENTER_MASS, PARTICLE_MASS, G, SOFTENING, rng);

  // One-time copy staging -> private
  {
    MTL::CommandBuffer *cb = queue->commandBuffer();
    MTL::BlitCommandEncoder *be = cb->blitCommandEncoder();
    be->copyFromBuffer(posStage, 0, pos[0], 0, bytes);
    be->copyFromBuffer(velStage, 0, vel[0], 0, bytes);
    be->copyFromBuffer(posStage, 0, pos[1], 0, bytes);
    be->copyFromBuffer(velStage, 0, vel[1], 0, bytes);
    be->endEncoding();
    cb->commit();
    cb->waitUntilCompleted();
  }

  uint32_t cur = 0, nxt = 1;
  bool running = true;

  // Left click gravity well
  bool mouseDown = false;
  float mouseWinX = cx, mouseWinY = cy;
  const float MOUSE_MASS = 15000.0f;

  // Right click heavy spawn queue (store window coords)
  std::vector<std::pair<float,float>> pendingHeavySpawns;

  // We overwrite indices 1..255 so they live in block 0.
  // This makes them always influence everyone (because shader always samples block 0).
  uint32_t heavyWrite = 1; // cycles 1..255

  uint32_t frame = 0;
  const uint32_t SEED = 0x9e3779b9u;

  while (running) {
    SDL_Event e;
    while (SDL_PollEvent(&e)) {
      if (e.type == SDL_QUIT) running = false;
      if (e.type == SDL_KEYDOWN && e.key.keysym.sym == SDLK_ESCAPE) running = false;

      if (e.type == SDL_MOUSEBUTTONDOWN && e.button.button == SDL_BUTTON_LEFT) {
        mouseDown = true;
        mouseWinX = (float)e.button.x;
        mouseWinY = (float)e.button.y;
      }
      if (e.type == SDL_MOUSEBUTTONUP && e.button.button == SDL_BUTTON_LEFT) {
        mouseDown = false;
      }
      if (e.type == SDL_MOUSEMOTION) {
        mouseWinX = (float)e.motion.x;
        mouseWinY = (float)e.motion.y;
      }

      // Right click -> spawn a heavy body at cursor
      if (e.type == SDL_MOUSEBUTTONDOWN && e.button.button == SDL_BUTTON_RIGHT) {
        pendingHeavySpawns.emplace_back((float)e.button.x, (float)e.button.y);
      }

      if (e.type == SDL_WINDOWEVENT &&
          e.window.event == SDL_WINDOWEVENT_SIZE_CHANGED) {
        SDL_Metal_GetDrawableSize(win, &drawableW, &drawableH);
        layer->setDrawableSize(CGSizeMake(drawableW, drawableH));
        diskRadius = 0.35f * (float)std::min(drawableW, drawableH);
      }
    }

    int winW = 0, winH = 0;
    SDL_GetWindowSize(win, &winW, &winH);
    if (winW <= 0 || winH <= 0) continue;

    SDL_Metal_GetDrawableSize(win, &drawableW, &drawableH);

    auto winToPxX = (float)drawableW / (float)winW;
    auto winToPxY = (float)drawableH / (float)winH;

    float mousePxX = mouseWinX * winToPxX;
    float mousePxY = mouseWinY * winToPxY;

    CA::MetalDrawable *drawable = layer->nextDrawable();
    if (!drawable) continue;

    MTL::CommandBuffer *cb = queue->commandBuffer();

    // Apply any right-click spawns BEFORE compute, into both ping-pong buffers
    if (!pendingHeavySpawns.empty()) {
      MTL::BlitCommandEncoder *be = cb->blitCommandEncoder();

      for (auto &sp : pendingHeavySpawns) {
        float sx = sp.first  * winToPxX;
        float sy = sp.second * winToPxY;

        uint32_t idx = heavyWrite;
        heavyWrite++;
        if (heavyWrite > 255) heavyWrite = 1;

        // write staging particle
        auto *pp = reinterpret_cast<float4 *>(onePos->contents());
        auto *vv = reinterpret_cast<float4 *>(oneVel->contents());
        pp[0] = {sx, sy, SPAWN_MASS, 0.0f};
        vv[0] = {0.0f, 0.0f, 0.0f, 0.0f};

        size_t off = sizeof(float4) * (size_t)idx;

        // copy into BOTH ping-pong states so it persists across swap
        be->copyFromBuffer(onePos, 0, pos[0], off, sizeof(float4));
        be->copyFromBuffer(oneVel, 0, vel[0], off, sizeof(float4));
        be->copyFromBuffer(onePos, 0, pos[1], off, sizeof(float4));
        be->copyFromBuffer(oneVel, 0, vel[1], off, sizeof(float4));
      }

      be->endEncoding();
      pendingHeavySpawns.clear();
    }

    // --- Compute pass ---
    Params params{};
    params.count = N;
    params.countPadded = NP;
    params.numBlocks = NUM_BLOCKS;
    params.sampleBlocks = SAMPLE_BLOCKS;

    params.dt = DT;
    params.width = (float)drawableW;
    params.height = (float)drawableH;
    params.softening = SOFTENING;

    params.G = G;
    params.mouseX = mousePxX;
    params.mouseY = mousePxY;
    params.mouseMass = MOUSE_MASS;

    params.mouseDown = mouseDown ? 1u : 0u;
    params.frame = frame;
    params.seed = SEED;
    params.pad0 = 0;

    MTL::ComputeCommandEncoder *ce = cb->computeCommandEncoder();
    ce->setComputePipelineState(cps);
    ce->setBuffer(pos[cur], 0, 0);
    ce->setBuffer(vel[cur], 0, 1);
    ce->setBuffer(pos[nxt], 0, 2);
    ce->setBuffer(vel[nxt], 0, 3);
    ce->setBytes(&params, sizeof(params), 4);

    MTL::Size tg = MTL::Size::Make(256, 1, 1);
    MTL::Size grid = MTL::Size::Make(NP, 1, 1);
    ce->dispatchThreads(grid, tg);
    ce->endEncoding();

    std::swap(cur, nxt);

    // --- Render pass ---
    MTL::RenderPassDescriptor *pass = MTL::RenderPassDescriptor::renderPassDescriptor();
    auto *ca0 = pass->colorAttachments()->object(0);
    ca0->setTexture(drawable->texture());
    ca0->setLoadAction(MTL::LoadActionClear);
    ca0->setStoreAction(MTL::StoreActionStore);
    ca0->setClearColor(MTL::ClearColor(0.0, 0.0, 0.0, 1.0));

    MTL::RenderCommandEncoder *re = cb->renderCommandEncoder(pass);
    re->setRenderPipelineState(rps);

    RenderParams rp{};
    rp.res[0] = (float)drawableW;
    rp.res[1] = (float)drawableH;
    rp.dpiScale = (winW > 0) ? ((float)drawableW / (float)winW) : 1.0f;

    re->setVertexBytes(&rp, sizeof(rp), 2);
    re->setVertexBuffer(pos[cur], 0, 0);
    re->setVertexBuffer(vel[cur], 0, 1);

    re->drawPrimitives(MTL::PrimitiveTypePoint, NS::UInteger(0), NS::UInteger(N));
    re->endEncoding();

    cb->presentDrawable(drawable);
    cb->commit();

    frame++;
  }

  pool->release();
  SDL_DestroyWindow(win);
  SDL_Quit();
  return 0;
}
