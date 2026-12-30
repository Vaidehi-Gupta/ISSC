# Isolated Single Source Characterization (ISSC) Pipeline
This repository contains the main codes used to create an ISSC pipeline. The ISSC pipeline takes one source at a time -- either a Double White Dwarf binary (DWD) or a triple system (tested on exoplanet or brown dwarf orbiting DWD, although, this is a general triples pipeline), characterizes the source as DWD or triple system and performs parameter estimation for the decided case.

To do this, I have first chunked the populations. In the populations, there are five realizations, 
__2: "s442", 3: "s352", 4: "s444", 5: "s555", 6: "s633"__
and eighr scenarios, 
__A1, A2, B1, B2, C1, C2, D1, D2__. I have chunked the poulation based on frequency by creating frequency bins. The file is called `poulation_chunker.py`.

Then I have created a Search Pipeline for both DWDs and triple systems.


