// The extension entry. Providers register per provider (q435b/provider.cpp);
// the qwen4 runtime and the qwen4_35b_a3b model layer come from the
// qwen4_35b_a3b host dependency.
#include <gufo/ext/registry.hpp>

void q435b_flavors_register(gufo::ext::Registry& registry) {
  (void)registry;
}
