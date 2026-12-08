#include "common.h"
#include <d3d11.h>
#include <dxgi.h>
int main(){
  HWND w=make_window(L"denial-gaming D3D11 test");
  DXGI_SWAP_CHAIN_DESC sd={}; sd.BufferCount=2; sd.BufferDesc.Format=DXGI_FORMAT_R8G8B8A8_UNORM; sd.BufferUsage=DXGI_USAGE_RENDER_TARGET_OUTPUT;
  sd.OutputWindow=w; sd.SampleDesc.Count=1; sd.Windowed=TRUE; sd.SwapEffect=DXGI_SWAP_EFFECT_FLIP_DISCARD;
  IDXGISwapChain *sc; ID3D11Device *dev; ID3D11DeviceContext *ctx; D3D_FEATURE_LEVEL fl;
  CHECK(D3D11CreateDeviceAndSwapChain(0,D3D_DRIVER_TYPE_HARDWARE,0,0,0,0,D3D11_SDK_VERSION,&sd,&sc,&dev,&fl,&ctx));
  IDXGIDevice *xd; dev->QueryInterface(__uuidof(IDXGIDevice),(void**)&xd); IDXGIAdapter *ad; xd->GetAdapter(&ad); DXGI_ADAPTER_DESC d; ad->GetDesc(&d);
  printf("D3D11 feature level %x, adapter %ls\n",(unsigned)fl,d.Description);
  ID3D11Texture2D *bb; CHECK(sc->GetBuffer(0,__uuidof(ID3D11Texture2D),(void**)&bb)); ID3D11RenderTargetView *rtv; CHECK(dev->CreateRenderTargetView(bb,0,&rtv));
  double t0=secs(); int n=0;
  while(pump() && secs()-t0<5){ float t=(float)(secs()-t0); float c[4]={0.5f+0.5f*sinf(t*2),0.5f+0.5f*sinf(t*2+2),0.5f+0.5f*sinf(t*2+4),1};
    ctx->OMSetRenderTargets(1,&rtv,0); ctx->ClearRenderTargetView(rtv,c); CHECK(sc->Present(1,0)); n++; }
  printf("frames %d in %.2f s, %.1f fps\n",n,secs()-t0,n/(secs()-t0)); return 0; }
