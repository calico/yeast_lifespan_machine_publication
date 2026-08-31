# Mocked-hardware resources

## `device.dxf`

CAD drawing of the microfluidic device, used by the mocked PCO camera
(`mocked_interfaces/mocked_dxf_scene.py`) to synthesize fake frames that track
the mocked stage position.

Coordinate convention (must hold for the fake images to line up with stage
coordinates):

- **Drawing units are microns.**
- **The DXF origin (0, 0) is the stage origin.** A stage position `(x, y)` in
  microns maps directly onto DXF coordinates; the camera is centered there.

If your DXF uses different units or a shifted origin, override at runtime:

- `MOCK_YLM_DXF` — path to a different DXF file
- `MOCK_YLM_DXF_UNITS_PER_UM` — drawing units per micron (default `1.0`)
- `MOCK_YLM_DXF_OFFSET_UM` — `"x,y"` micron offset added to the stage position
- `MOCK_YLM_PIXEL_SIZE` — microns per pixel (default `6.45/40 = 0.16125`)
- `MOCK_YLM_CAMERA_ROTATION` — camera rotation in degrees (default `0`)

Appearance of the fake frames (brightfield by default — dark features on a
bright field):

- `MOCK_YLM_DXF_INVERT` — dark-on-bright brightfield look (default on); set to
  `0` for bright features on black
- `MOCK_YLM_DXF_FEATURE_LEVEL` — feature/background contrast, uint16 (default
  `50000`)
- `MOCK_YLM_DXF_BACKGROUND_LEVEL` — background level for inverted mode (default
  `52000`)
- `MOCK_YLM_DXF_NOISE` — uniform additive sensor noise `0..N` (default `10000`)
- `MOCK_YLM_DXF_LINE_THICKEN` — stroke width in px so features read clearly
  at 40x (default `3`)

Where the mocked stage powers on (so the first frame shows a device feature):

- `MOCK_YLM_STAGE_START_UM` — `"x,y,z"` microns (default `"36601,78893,0"`, an
  input-port array in Row 1). Set by the mocked ASI stage in
  `mocked_interfaces/mocked_asi_serial.py`.

Some coordinates (microns) that frame device features at the native ~330 um FOV:

| x, y            | shows                                       |
|-----------------|---------------------------------------------|
| `36601, 78893`  | array of input-port traps (the demo default)|
| `8904, 50903`   | four catcher corners                        |
| `6762, 50308`   | edge of a large catcher arm                 |

The `input` layer spans roughly x `5000..95000`, y `11000..90000`; catchers
x `5500..94500`, y `28400..88400`.

On first use the renderer bakes the DXF into flat polylines (INSERTs exploded,
ACIS solids dropped) — ~1 minute for a complex drawing — and caches the result
next to the DXF (`device.dxf.geomcache.pkl`), keyed on the file's content hash.
Subsequent startups just unpickle it (well under a second) and need neither
`ezdxf` nor the DXF file. The Docker image bakes this cache at build time so the
demo container starts instantly; the cache is git-ignored (large, derived).
