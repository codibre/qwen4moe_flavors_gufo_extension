// The extension entry. Providers register per provider (qwen4moe/provider.cpp);
// the qwen4 runtime and the qwen4_35b_a3b model layer come from the
// qwen4_35b_a3b host dependency.
#include <gufo/ext/registry.hpp>

void qwen4moe_flavors_register(gufo::ext::Registry& registry) {
  (void)registry;
}
