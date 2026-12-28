# Image Enhancement Studio — Devesh Hukmani

Imaging Technologies capstone module for SRH ImageViewer v2. Six NumPy operations: automatic enhancement, percentile contrast stretching, gamma correction, histogram equalization, box blur and unsharp masking.

## Integration and Usage

The Image Enhancement Studio is designed as an independent module for the SRH ImageViewer application, without requiring modifications to the existing application architecture.

1. Copy `src/modules/devesh_hukmani/` into the application's `src/modules/` directory.
2. Install the application dependencies and Pillow.
3. Launch the application using `python main_app.py` from the `src` directory.
4. Select **Devesh Hukmani | Enhancement Studio**.
5. Load an image, select a transformation, adjust the parameters and apply the processing.

## Testing

The image-processing algorithms can be tested independently of the graphical interface. Full integration testing with the original course application remains pending.
