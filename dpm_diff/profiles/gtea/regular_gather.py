"""Original regular gather forward; fixed-order inverse-window backward, K5/K7."""
import ast,inspect,textwrap
import torch
from torch.nn import functional as F
_ORIGINAL_ATTENTION=None
CALLS=0

class RegularGather(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,dim,index,dilation,kernel):
        if dim!=2 or x.ndim!=3 or kernel not in (5,7):raise ValueError('Expected Decoder K5/K7 temporal gather')
        t=index.numel()//kernel
        if index.numel()!=t*kernel or x.shape[-1]!=t+(kernel-1)*dilation:raise ValueError('Unexpected regular Decoder topology')
        ctx.t=t;ctx.dilation=dilation;ctx.kernel=kernel
        return torch.index_select(x,dim,index)
    @staticmethod
    def backward(ctx,g):
        global CALLS
        b,c,_=g.shape;t=ctx.t;d=ctx.dilation;k=ctx.kernel;s=t+(k-1)*d
        padded=F.pad(g.reshape(b,c,t,k).flip(-1),(0,0,(k-1)*d,(k-1)*d))
        strides=padded.stride()
        contributions=padded.as_strided((b,c,s,k),(strides[0],strides[1],strides[2],strides[3]+d*strides[2]))
        CALLS+=1
        return contributions.sum(-1),None,None,None,None

def regular_select(x,dim,index,dilation,kernel):return RegularGather.apply(x,dim,index,dilation,kernel)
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
                node.func=ast.Name(id='_regular_select',ctx=ast.Load())
                node.args.extend([ast.Attribute(value=ast.Name(id='self',ctx=ast.Load()),attr=x,ctx=ast.Load()) for x in ['dilation','kernel_size']])
            return node
    namespace=dict(cls.attention.__globals__,_regular_select=regular_select)
    exec(compile(ast.fix_missing_locations(Rewrite().visit(tree)),'<deterministic-K5-K7-gather>','exec'),namespace)
    cls.attention=namespace['attention']
def deactivate():
    global _ORIGINAL_ATTENTION
    if _ORIGINAL_ATTENTION is not None:
        import model
        model.MixedConvAttentionLayerV2.attention=_ORIGINAL_ATTENTION;_ORIGINAL_ATTENTION=None
