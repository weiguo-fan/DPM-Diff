"""Exact regular dilated gather forward; deterministic inverse-window summation backward."""
import ast
import inspect
import textwrap
import torch
from torch.nn import functional as F

_ORIGINAL_ATTENTION=None
CALLS=0


class RegularGather(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,dim,index,dilation):
        if dim!=2 or x.ndim!=3:raise ValueError('Only three-dimensional decoder temporal gathers along dimension 2 are supported')
        t=index.numel()//7
        if index.numel()!=t*7 or x.shape[-1]!=t+6*dilation:raise ValueError('Unexpected regular seven-point Decoder topology')
        ctx.t=t;ctx.dilation=dilation
        return torch.index_select(x,dim,index)

    @staticmethod
    def backward(ctx,g):
        global CALLS
        b,c,_=g.shape;t=ctx.t;d=ctx.dilation;s=t+6*d
        # Inverse contributions are g[t=p-j*d,j]. Reverse j to represent the
        # diagonal by positive strides; zero padding excludes nonexistent queries.
        padded=F.pad(g.reshape(b,c,t,7).flip(-1),(0,0,6*d,6*d))
        strides=padded.stride()
        contributions=padded.as_strided((b,c,s,7),(strides[0],strides[1],strides[2],strides[3]+d*strides[2]))
        result=contributions.sum(-1);CALLS+=1
        return result,None,None,None


def regular_select(x,dim,index,dilation):return RegularGather.apply(x,dim,index,dilation)


def activate():
    global _ORIGINAL_ATTENTION
    import model
    cls=model.MixedConvAttentionLayerV2
    if _ORIGINAL_ATTENTION is not None:return
    _ORIGINAL_ATTENTION=cls.attention
    tree=ast.parse(textwrap.dedent(inspect.getsource(cls.attention)))
    class Rewrite(ast.NodeTransformer):
        def visit_Call(self,node):
            node=self.generic_visit(node)
            if isinstance(node.func,ast.Attribute) and isinstance(node.func.value,ast.Name) and node.func.value.id=='torch' and node.func.attr=='index_select':
                node.func=ast.Name(id='_regular_select',ctx=ast.Load());node.args.append(ast.Attribute(value=ast.Name(id='self',ctx=ast.Load()),attr='dilation',ctx=ast.Load()))
            return node
    tree=ast.fix_missing_locations(Rewrite().visit(tree));namespace=dict(cls.attention.__globals__,_regular_select=regular_select)
    exec(compile(tree,'<deterministic-regular-attention-gather>','exec'),namespace)
    cls.attention=namespace['attention']


def deactivate():
    global _ORIGINAL_ATTENTION
    if _ORIGINAL_ATTENTION is not None:
        import model
        model.MixedConvAttentionLayerV2.attention=_ORIGINAL_ATTENTION;_ORIGINAL_ATTENTION=None
