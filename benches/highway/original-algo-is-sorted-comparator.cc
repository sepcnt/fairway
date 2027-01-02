// Compile the upstream custom-comparator group alongside the default group.
#define FAIRWAY_SORTED_COMPARATOR_TU 1
// This secondary TU does not register an upstream standalone main.
// Use private registry names for the two header-defined support functions.
#define GetRunAll FairwaySecondaryRunAll
#define GetFuncAndNames FairwaySecondaryFuncAndNames
#define RegisterRunAll FairwaySecondaryRegisterRunAll
#define RegisterTest FairwaySecondaryRegisterTest
#include "original-algo-is-sorted.cc"
