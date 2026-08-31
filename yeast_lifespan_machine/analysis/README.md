 # Workflow
* Images for each position are identified
* Images are transferred locally to `SSD`
* Reference slice is loaded into memory
* Image from each timepoint is loaded and stack_registration is run to get drift
* Each image is then loaded:
* Drift is applied
* Loop over catcher_locations
* Crop at catcher
*
