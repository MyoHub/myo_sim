# Marker sets

Standard motion-capture marker sets as optional site overlays. Each `*.xml` file holds one `<site>` per marker inside a
`<body>` named like the model body it belongs to, positioned in that body's frame. `myo_sim.markersets.add_markerset(spec, name)`
adds the sites to a loaded, uncompiled spec; no registered model includes them. The site class records how well a
position is known (`myomarker_anatomical`, `myomarker_reference`, `myomarker_fitted`, `myomarker_nominal`), and the
header of each file lists its sources.

The `myomarker_fitted` sites of `bath_running.xml` were fitted to the published static trials of the
Bath dataset; the citation, method and fit residuals are in `LICENSE-BATH-RUNNING.txt`.

## Third-party data

| File | Source | License |
|---|---|---|
| `opensim_rajagopal2016.xml` | OpenSim Rajagopal 2016 scaling marker set (opensim-models) | MIT, see `LICENSE-OPENSIM-RAJAGOPAL.txt` |
| `opensim_gait2392.xml` | OpenSim gait2392 scaling marker set (opensim-models) | CC BY 3.0, see `LICENSE-OPENSIM-GAIT2392.txt` |
| `bath_running.xml` | University of Bath running dataset, doi:10.15125/BATH-01341 | CC BY 4.0, see `LICENSE-BATH-RUNNING.txt` |

The Plug-in Gait, CMU and OptiTrack sets contain no copied positions: marker names follow the published documentation,
and each marker sits on an existing model landmark site or was placed from the written description. The CMU Graphics Lab Motion Capture Database was
created with funding from NSF EIA-0196217.
