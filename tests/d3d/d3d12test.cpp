#include "common.h"
#include <d3d12.h>
#include <dxgi1_4.h>
int main(){
  HWND w=make_window(L"denial-gaming D3D12 test");
  IDXGIFactory4 *f; CHECK(CreateDXGIFactory1(__uuidof(IDXGIFactory4),(void**)&f));
  IDXGIAdapter1 *ad; CHECK(f->EnumAdapters1(0,&ad)); DXGI_ADAPTER_DESC1 d; ad->GetDesc1(&d);
  ID3D12Device *dev; CHECK(D3D12CreateDevice(ad,D3D_FEATURE_LEVEL_11_0,__uuidof(ID3D12Device),(void**)&dev));
  D3D_FEATURE_LEVEL want[]={D3D_FEATURE_LEVEL_12_2,D3D_FEATURE_LEVEL_12_1,D3D_FEATURE_LEVEL_12_0,D3D_FEATURE_LEVEL_11_1,D3D_FEATURE_LEVEL_11_0};
  D3D12_FEATURE_DATA_FEATURE_LEVELS fls={5,want}; dev->CheckFeatureSupport(D3D12_FEATURE_FEATURE_LEVELS,&fls,sizeof fls);
  D3D12_FEATURE_DATA_SHADER_MODEL sm={D3D_SHADER_MODEL_6_6}; dev->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL,&sm,sizeof sm);
  printf("D3D12 max feature level %x, shader model %x, adapter %ls\n",(unsigned)fls.MaxSupportedFeatureLevel,(unsigned)sm.HighestShaderModel,d.Description);
  D3D12_COMMAND_QUEUE_DESC qd={}; ID3D12CommandQueue *q; CHECK(dev->CreateCommandQueue(&qd,__uuidof(ID3D12CommandQueue),(void**)&q));
  DXGI_SWAP_CHAIN_DESC1 sd={}; sd.Width=1280; sd.Height=720; sd.Format=DXGI_FORMAT_R8G8B8A8_UNORM; sd.SampleDesc.Count=1; sd.BufferUsage=DXGI_USAGE_RENDER_TARGET_OUTPUT; sd.BufferCount=2; sd.SwapEffect=DXGI_SWAP_EFFECT_FLIP_DISCARD;
  IDXGISwapChain1 *sc1; CHECK(f->CreateSwapChainForHwnd(q,w,&sd,0,0,&sc1)); IDXGISwapChain3 *sc; sc1->QueryInterface(__uuidof(IDXGISwapChain3),(void**)&sc);
  D3D12_DESCRIPTOR_HEAP_DESC hd={D3D12_DESCRIPTOR_HEAP_TYPE_RTV,2}; ID3D12DescriptorHeap *heap; CHECK(dev->CreateDescriptorHeap(&hd,__uuidof(ID3D12DescriptorHeap),(void**)&heap));
  UINT inc=dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV); ID3D12Resource *bb[2];
  for(int i=0;i<2;i++){ CHECK(sc->GetBuffer(i,__uuidof(ID3D12Resource),(void**)&bb[i])); D3D12_CPU_DESCRIPTOR_HANDLE hnd=heap->GetCPUDescriptorHandleForHeapStart(); hnd.ptr+=i*inc; dev->CreateRenderTargetView(bb[i],0,hnd); }
  ID3D12CommandAllocator *al; CHECK(dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT,__uuidof(ID3D12CommandAllocator),(void**)&al));
  ID3D12GraphicsCommandList *cl; CHECK(dev->CreateCommandList(0,D3D12_COMMAND_LIST_TYPE_DIRECT,al,0,__uuidof(ID3D12GraphicsCommandList),(void**)&cl)); cl->Close();
  ID3D12Fence *fe; CHECK(dev->CreateFence(0,D3D12_FENCE_FLAG_NONE,__uuidof(ID3D12Fence),(void**)&fe)); UINT64 fv=0; HANDLE ev=CreateEventW(0,0,0,0);
  double t0=secs(); int n=0;
  while(pump() && secs()-t0<5){ UINT i=sc->GetCurrentBackBufferIndex(); al->Reset(); cl->Reset(al,0);
    D3D12_RESOURCE_BARRIER b={}; b.Type=D3D12_RESOURCE_BARRIER_TYPE_TRANSITION; b.Transition.pResource=bb[i]; b.Transition.Subresource=D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    b.Transition.StateBefore=D3D12_RESOURCE_STATE_PRESENT; b.Transition.StateAfter=D3D12_RESOURCE_STATE_RENDER_TARGET; cl->ResourceBarrier(1,&b);
    D3D12_CPU_DESCRIPTOR_HANDLE hnd=heap->GetCPUDescriptorHandleForHeapStart(); hnd.ptr+=i*inc; float t=(float)(secs()-t0);
    float c[4]={0.5f+0.5f*sinf(t*2+4),0.5f+0.5f*sinf(t*2),0.5f+0.5f*sinf(t*2+2),1}; cl->ClearRenderTargetView(hnd,c,0,0);
    b.Transition.StateBefore=D3D12_RESOURCE_STATE_RENDER_TARGET; b.Transition.StateAfter=D3D12_RESOURCE_STATE_PRESENT; cl->ResourceBarrier(1,&b); cl->Close();
    q->ExecuteCommandLists(1,(ID3D12CommandList**)&cl); CHECK(sc->Present(1,0)); q->Signal(fe,++fv); fe->SetEventOnCompletion(fv,ev); WaitForSingleObject(ev,INFINITE); n++; }
  printf("frames %d in %.2f s, %.1f fps\n",n,secs()-t0,n/(secs()-t0)); return 0; }
