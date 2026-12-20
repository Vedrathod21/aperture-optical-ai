# Aperture — Physical Implementation Guide (Android)

## Goal
Reproduce the optical encoder on commodity hardware so that a real camera sensor becomes an analog AI preprocessor.

## Bill of Materials (Low-Cost Path)

| Item | Notes | Approx. Cost |
|------|-------|--------------|
| Old Android phone or spare camera module | Prefer modules with accessible raw output | $0–30 |
| Binary coded aperture | Chrome-on-glass photomask or laser-printed high-contrast film | $20–80 |
| Spacer / mount | 0.5–2 mm air gap or thin glass | $5 |
| Illumination | Controlled LED panel or ambient for first tests | — |
| Capture software | Camera2 RAW API / Open Camera / libcamera | Free |

## Steps

1. **Sensor access**  
   - Use a secondary camera or remove the main lens assembly.  
   - Confirm you can obtain 8–12 bit raw frames (not ISP-processed JPEG).

2. **Mask fabrication**  
   - Design a  binary pattern (random or optimized) at the native resolution of the sensor (or a downsampled region).  
   - Print or order a chrome mask; alternative: high-resolution film transparency.

3. **Assembly**  
   - Place mask parallel to the sensor, 0.5–2 mm away.  
   - Secure against vibration and light leaks.

4. **Calibration**  
   - Capture the point-spread function (PSF) with a distant point source or small LED.  
   - Optionally measure the full system matrix A by displaying basis patterns.

5. **Classification experiment**  
   - Display MNIST digits (or printed digits) under controlled lighting.  
   - Capture raw multiplexed frames.  
   - Train the same linear (or small CNN) classifier used in the simulation.

6. **Toward generation**  
   - Replace fixed mask with a programmable SLM or meta-optic.  
   - Jointly optimize optical encoder + digital generative model (VAE / diffusion head).

## Safety & Practical Notes

- Avoid ESD damage to the sensor.  
- Do not operate the phone with the battery exposed or modified beyond simple lens removal.  
- For any generative AI claims, measure energy per inference against a pure digital baseline on the same device.

## Success Criteria for Physical Prototype

- Test accuracy on real captured digits significantly above chance (≥ 40–50% with a linear classifier is already a strong signal).  
- Measurement dimensionality can later be reduced (sensor binning) while preserving accuracy — demonstrating optical compression.
