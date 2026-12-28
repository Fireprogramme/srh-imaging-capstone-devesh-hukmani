"""NumPy image enhancement module for SRH ImageViewer v2."""
import numpy as np
from PIL import Image, ImageOps
from PySide6.QtCore import Signal
from PySide6.QtWidgets import QWidget,QVBoxLayout,QLabel,QPushButton,QComboBox,QStackedWidget,QDoubleSpinBox,QSpinBox
from modules.i_image_module import IImageModule

def _channels(image):
    if image.ndim == 2: return image,None
    if image.ndim == 3 and image.shape[-1] in (3,4):
        return image[...,:3],image[...,3:] if image.shape[-1]==4 else None
    raise ValueError('Expected grayscale, RGB or RGBA image')

def _max_value(image):
    return float(np.iinfo(image.dtype).max) if np.issubdtype(image.dtype,np.integer) else 1.0

def _restore(original,rgb,alpha):
    rgb=np.clip(rgb,0,_max_value(original))
    if np.issubdtype(original.dtype,np.integer): rgb=np.rint(rgb)
    rgb=rgb.astype(original.dtype)
    return np.concatenate([rgb,alpha],axis=-1) if alpha is not None else rgb

def _luminance(rgb):
    return rgb.astype(float) if rgb.ndim==2 else np.tensordot(rgb.astype(float),[.2126,.7152,.0722],axes=([-1],[0]))

def _reapply_luminance(rgb,target):
    old=_luminance(rgb)
    if rgb.ndim==2: return target
    return np.where((old<1e-10)[...,None],target[...,None],rgb.astype(float)*(target/np.maximum(old,1e-10))[...,None])

def percentile_contrast(image,low=1.,high=99.):
    rgb,alpha=_channels(image)
    lum=_luminance(rgb)
    a,b=np.percentile(lum,[low,high])
    if b<=a: return image.copy()
    target=np.clip((lum-a)/(b-a),0,1)*_max_value(image)
    return _restore(image,_reapply_luminance(rgb,target),alpha)

def gamma_correction(image,gamma=.8):
    if gamma<=0: raise ValueError('Gamma must be positive')
    rgb,alpha=_channels(image)
    maximum=_max_value(image)
    return _restore(image,maximum*np.clip(rgb.astype(float)/maximum,0,1)**gamma,alpha)

def histogram_equalization(image,strength=.75):
    rgb,alpha=_channels(image)
    maximum=_max_value(image)
    lum=np.clip(_luminance(rgb)/maximum,0,1)
    levels=(lum*255).astype(np.int32)
    counts=np.bincount(levels.ravel(),minlength=256)
    nonzero=np.flatnonzero(counts)
    if len(nonzero)<2: return image.copy()
    cdf=counts.cumsum().astype(float)
    base=cdf[nonzero[0]]
    eq=np.clip((cdf[levels]-base)/(cdf[-1]-base),0,1)
    return _restore(image,_reapply_luminance(rgb,((1-strength)*lum+strength*eq)*maximum),alpha)

def box_blur(image,radius=2):
    radius=int(radius)
    if radius<0: raise ValueError('Negative radius')
    if radius==0: return image.copy()
    rgb,alpha=_channels(image)
    x=rgb.astype(float)
    for axis in (0,1):
        padding=[(0,0)]*x.ndim
        padding[axis]=(radius,radius)
        padded=np.pad(x,padding,mode='reflect' if x.shape[axis]>1 else 'edge')
        csum=np.cumsum(padded,axis=axis,dtype=float)
        csum=np.concatenate([np.zeros_like(np.take(csum,[0],axis=axis)),csum],axis=axis)
        left=np.arange(x.shape[axis])
        x=(np.take(csum,left+2*radius+1,axis=axis)-np.take(csum,left,axis=axis))/(2*radius+1)
    return _restore(image,x,alpha)

def unsharp_mask(image,radius=2,amount=1.25):
    rgb,alpha=_channels(image)
    blurred,_=_channels(box_blur(image,radius))
    x=rgb.astype(float)
    return _restore(image,x+amount*(x-blurred.astype(float)),alpha)

def auto_enhance(image,gamma=.85,contrast_low=1.,contrast_high=99.,sharpen=.5):
    return unsharp_mask(gamma_correction(percentile_contrast(image,contrast_low,contrast_high),gamma),1,sharpen)

class _Params(QWidget):
    def __init__(self,specs=(),parent=None):
        super().__init__(parent)
        self.inputs={}
        layout=QVBoxLayout(self)
        for key,label,lo,hi,default,step,integer in specs:
            layout.addWidget(QLabel(label))
            spin=QSpinBox() if integer else QDoubleSpinBox()
            spin.setRange(lo,hi)
            spin.setValue(default)
            spin.setSingleStep(step)
            layout.addWidget(spin)
            self.inputs[key]=spin
        if not specs: layout.addWidget(QLabel('One click: contrast, gamma and sharpening.'))
        layout.addStretch()
    def get_params(self):
        return {key:control.value() for key,control in self.inputs.items()}

class DeveshHukmaniControlsWidget(QWidget):
    process_requested=Signal(dict)
    def __init__(self,module_manager,parent=None):
        super().__init__(parent)
        self.module_manager=module_manager
        layout=QVBoxLayout(self)
        layout.addWidget(QLabel('<h3>Devesh | Image Enhancement Studio</h3>'))
        self.selector=QComboBox()
        self.stack=QStackedWidget()
        layout.addWidget(self.selector)
        layout.addWidget(self.stack)
        operations={
            'Auto Enhance':[],
            'Percentile Contrast Stretch':[('low','Low percentile (%)',0.,20.,1.,.5,False),('high','High percentile (%)',80.,100.,99.,.5,False)],
            'Gamma Correction':[('gamma','Gamma (under 1 brightens)',.1,3.,.8,.05,False)],
            'Histogram Equalization':[('strength','Strength',0.,1.,.75,.05,False)],
            'Box Blur':[('radius','Radius',0,12,2,1,True)],
            'Unsharp Mask':[('radius','Radius',1,12,2,1,True),('amount','Amount',0.,3.,1.25,.1,False)]}
        self.widgets={}
        for name,specs in operations.items():
            widget=_Params(specs)
            self.widgets[name]=widget
            self.selector.addItem(name)
            self.stack.addWidget(widget)
        self.selector.currentIndexChanged.connect(self.stack.setCurrentIndex)
        button=QPushButton('Apply Processing')
        layout.addWidget(button)
        button.clicked.connect(self._apply)
        layout.addStretch()
    def _apply(self):
        operation=self.selector.currentText()
        self.process_requested.emit({'operation':operation,**self.widgets[operation].get_params()})

class DeveshHukmaniImageModule(IImageModule):
    def get_name(self): return 'Devesh Hukmani | Enhancement Studio'
    def get_supported_formats(self): return ['png','jpg','jpeg','bmp','tif','tiff','webp']
    def create_control_widget(self,parent=None,module_manager=None):
        widget=DeveshHukmaniControlsWidget(module_manager,parent)
        if module_manager is not None:
            widget.process_requested.connect(module_manager.apply_processing_to_current_image)
        return widget
    def load_image(self,file_path):
        try:
            with Image.open(file_path) as source:
                image=ImageOps.exif_transpose(source)
                if image.mode not in ('L','RGB','RGBA'):
                    image=image.convert('RGBA' if 'A' in image.getbands() else 'RGB')
                array=np.asarray(image).copy()
            return True,array,{'name':file_path.split('/')[-1],'rgb':array.ndim==3,'contrast_limits':(0,255)},None
        except Exception as exc:
            print(f'Unable to open image {file_path}: {exc}')
            return False,None,{},None
    def process_image(self,image_data,metadata,params=None):
        p=dict(params or {})
        operation=p.pop('operation','Auto Enhance')
        methods={'Auto Enhance':auto_enhance,'Percentile Contrast Stretch':percentile_contrast,'Gamma Correction':gamma_correction,'Histogram Equalization':histogram_equalization,'Box Blur':box_blur,'Unsharp Mask':unsharp_mask}
        if operation not in methods: raise ValueError(f'Unsupported operation: {operation}')
        return methods[operation](image_data,**p)
