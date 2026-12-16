// Compile the independent index extrema groups in parallel with the primary TU.
#define FAIRWAY_EXTREMA_INDEX_TU 1
// This secondary TU does not register an upstream standalone main.
// Use private registry names for the two header-defined support functions.
#define GetRunAll FairwaySecondaryRunAll
#define GetFuncAndNames FairwaySecondaryFuncAndNames
#define RegisterRunAll FairwaySecondaryRegisterRunAll
#define RegisterTest FairwaySecondaryRegisterTest
#include "original-algo-minmax.cc"
