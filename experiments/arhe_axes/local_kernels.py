"""Fused CUDA kernels for the local ROI path."""
import triton
import triton.language as tl


@triton.jit
def warp_u8(image, sizes, ids, mats, out, height:tl.constexpr, width:tl.constexpr,
            block:tl.constexpr):
    n=tl.program_id(0)
    k=tl.load(ids+n)//300
    i=tl.program_id(1)*block+tl.arange(0,block)
    x=((i%64)-31.5)/32
    y=((i//64)-31.5)/32
    mat=mats+9*n
    z=x*tl.load(mat+6)+y*tl.load(mat+7)+tl.load(mat+8)
    w=tl.load(sizes+2*k)
    h=tl.load(sizes+2*k+1)
    xx=(x*tl.load(mat)+y*tl.load(mat+1)+tl.load(mat+2))/z*(w/640.)-.5
    yy=(x*tl.load(mat+3)+y*tl.load(mat+4)+tl.load(mat+5))/z*(h/480.)-.5
    xx=tl.extra.cuda.libdevice.rint(xx*32)/32
    yy=tl.extra.cuda.libdevice.rint(yy*32)/32
    ix=tl.floor(xx).to(tl.int32)
    iy=tl.floor(yy).to(tl.int32)
    a=xx-ix
    b=yy-iy
    src=image+k*height*width
    v00=tl.load(src+iy*width+ix,(ix>=0)&(ix<w)&(iy>=0)&(iy<h),0).to(tl.float32)
    v01=tl.load(src+iy*width+ix+1,(ix+1>=0)&(ix+1<w)&(iy>=0)&(iy<h),0).to(tl.float32)
    v10=tl.load(src+(iy+1)*width+ix,(ix>=0)&(ix<w)&(iy+1>=0)&(iy+1<h),0).to(tl.float32)
    v11=tl.load(src+(iy+1)*width+ix+1,(ix+1>=0)&(ix+1<w)&(iy+1>=0)&(iy+1<h),0).to(tl.float32)
    value=(1-a)*(1-b)*v00+a*(1-b)*v01+(1-a)*b*v10+a*b*v11
    tl.store(out+n*4096+i,tl.floor(value+.5))


@triton.jit
def candidate_ncc(u,v,index,out,block:tl.constexpr):
    n=tl.program_id(0)
    s=tl.program_id(1)
    k=tl.program_id(2)*block+tl.arange(0,block)
    d=tl.arange(0,64)
    j=tl.load(index+s*49+k,k<49,0)
    a=tl.load(u+(n*64+s)*64+d)
    b=tl.load(v+(n*441+j[:,None])*64+d[None,:],k[:,None]<49,0)
    tl.store(out+(n*64+s)*49+k,tl.sum(b*a[None,:],1),k<49)
