#pragma once

#include <cstdlib>
#include <iostream>

// Stops the fuzzer, which then saves the input.
#define REQUIRE(cond)                                                                        \
    do {                                                                                     \
        if (!(cond)) {                                                                       \
            std::cerr << "FAIL at " << __FILE__ << ":" << __LINE__ << ": " << #cond << "\n"; \
            std::abort();                                                                    \
        }                                                                                    \
    } while (false)
