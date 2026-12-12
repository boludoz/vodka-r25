// Taken from SIXTY (github.com/sixty3dmax/SIXTY, commit 5d0d9f824c4e, GPL-3.0-or-later) for Vodka 0.5.5 R25.11.
// Vodka's view_heap_layout.hlsli is byte-identical to SIXTY's, so the heap slots need no adaptation.
// be6ce5d849d51127, compute: CS_ShadowRenderTiledCascadesCB_9945271c_Wrapped.
// Structured SM 6.6 -O3 checkerboard tiled cascade shadow shader (1:1 faithful to console shader).

#define TILED_SHADOW_ALPHA_CB 0
#include "tiled_cascade_shadows.hlsli"
