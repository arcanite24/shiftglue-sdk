/**
 * @file        tests/unit/codegen/fm4_opcodes_and_scanner_test.cpp
 * @brief       Tests for extended CR/branch PPC opcodes and FunctionScanner
 *              jump-table bounds + lwzx RA/RB ordering.
 */

#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <rex/codegen/binary_view.h>
#include <rex/codegen/codegen_context.h>
#include <rex/codegen/function_scanner.h>
#include <rex/codegen/test_support.h>

using namespace rex::codegen;

namespace {

constexpr uint32_t kBase = 0x82000000;
constexpr uint32_t kBlr = 0x4E800020;
constexpr uint32_t kNop = 0x60000000;

void AppendBE32(std::vector<uint8_t>& out, uint32_t word) {
  out.push_back(uint8_t(word >> 24));
  out.push_back(uint8_t(word >> 16));
  out.push_back(uint8_t(word >> 8));
  out.push_back(uint8_t(word));
}

bool Has(const std::string& code, std::string_view needle) {
  return code.find(needle) != std::string::npos;
}

// Encoders for hand-assembled big-endian PPC words.
constexpr uint32_t Cmpli(uint8_t cr, uint8_t ra, uint16_t uimm) {
  return (10u << 26) | (uint32_t(cr) << 23) | (uint32_t(ra) << 16) | uimm;
}
constexpr uint32_t Bgt(uint8_t cr, int16_t disp) {
  uint8_t bi = uint8_t(cr * 4 + 1);
  return (16u << 26) | (12u << 21) | (uint32_t(bi) << 16) | (uint16_t(disp) & 0xFFFCu);
}
constexpr uint32_t Rlwinm(uint8_t ra, uint8_t rs, uint8_t sh, uint8_t mb, uint8_t me) {
  return (21u << 26) | (uint32_t(rs) << 21) | (uint32_t(ra) << 16) | (uint32_t(sh) << 11) |
         (uint32_t(mb) << 6) | (uint32_t(me) << 1);
}
constexpr uint32_t Lis(uint8_t rt, uint16_t hi) {
  return (15u << 26) | (uint32_t(rt) << 21) | hi;
}
constexpr uint32_t Addi(uint8_t rt, uint8_t ra, int16_t lo) {
  return (14u << 26) | (uint32_t(rt) << 21) | (uint32_t(ra) << 16) | uint16_t(lo);
}
constexpr uint32_t Lwzx(uint8_t rt, uint8_t ra, uint8_t rb) {
  return (31u << 26) | (uint32_t(rt) << 21) | (uint32_t(ra) << 16) | (uint32_t(rb) << 11) |
         (23u << 1);
}
constexpr uint32_t Mtctr(uint8_t rs) {
  return (31u << 26) | (uint32_t(rs) << 21) | (9u << 16) | (467u << 1);
}
constexpr uint32_t kBctr = 0x4E800420;

}  // namespace

TEST_CASE("All 11 extended CR and branch opcodes emit valid C++ with zero REX_UNIMPLEMENTED",
          "[codegen][opcodes]") {
  const std::vector<uint32_t> words = {
      0x41460008,  // bdzt    cr1*4+eq, +8 (jumps over nop to loc_82000008)
      kNop,
      0x4C050020,  // bdnzflr cr1*4+gt
      0x4D090020,  // bdnztlr cr2*4+gt
      0x4C4E0020,  // bdzflr  cr3*4+eq
      0x4D530020,  // bdztlr  cr4*4+so
      0x4C970420,  // bnsctr  cr5
      0x4D9B0420,  // bsoctr  cr6
      0x4CC63182,  // crclr   6  (cr1.eq = 0)
      0x4D6B5A42,  // crset   11 (cr2.so = 1)
      0x4D873B82,  // crmove  12, 7 (cr3.lt = cr1.so)
      0x4E221042,  // crnot   17, 2 (cr4.gt = !cr0.eq)
      kBlr,
  };

  std::vector<uint8_t> data;
  for (uint32_t w : words)
    AppendBE32(data, w);

  TestModule module;
  module.Load(kBase, data.data(), data.size());

  RecompilerConfig config;
  config.projectName = "opcodes_test";
  config.interiorResume = false;
  CodegenContext ctx = CodegenContext::Create(BinaryView::fromModule(module), std::move(config));

  const uint32_t size = static_cast<uint32_t>(words.size() * 4);
  auto* node = ctx.graph.addFunction(kBase, size, FunctionAuthority::DISCOVERED, true);
  REQUIRE(node != nullptr);
  node->discover({{kBase, size}}, {}, {});
  ctx.graph.setFunctionName(kBase, "test_opcodes");
  node->seal();

  EmitContext emitCtx{ctx.binary(), ctx.Config(), ctx.graph, kBase, {}};
  const std::string code = node->emitCpp(emitCtx);
  INFO(code);

  CHECK_FALSE(Has(code, "REX_UNIMPLEMENTED"));
  CHECK(Has(code, "if (ctx.ctr.u32 == 0 && ctx.cr1.eq) goto loc_82000008;"));
  CHECK(Has(code, "if (ctx.ctr.u32 != 0 && !ctx.cr1.gt) return;"));
  CHECK(Has(code, "if (ctx.ctr.u32 != 0 && ctx.cr2.gt) return;"));
  CHECK(Has(code, "if (ctx.ctr.u32 == 0 && !ctx.cr3.eq) return;"));
  CHECK(Has(code, "if (ctx.ctr.u32 == 0 && ctx.cr4.so) return;"));
  CHECK(Has(code, "if (!ctx.cr5.so) {"));
  CHECK(Has(code, "if (ctx.cr6.so) {"));
  CHECK(Has(code, "ctx.cr1.eq = 0;"));
  CHECK(Has(code, "ctx.cr2.so = 1;"));
  CHECK(Has(code, "ctx.cr3.lt = ctx.cr1.so;"));
  CHECK(Has(code, "ctx.cr4.gt = !ctx.cr0.eq;"));
}

TEST_CASE("FunctionScanner bounds combine clrlwi with tighter cmplwi and resolve lwzx RA/RB",
          "[codegen][scanner]") {
  // Layout at kBase = 0x82000000:
  //   0x00..0x24: switch code (9 instructions, bctr at +0x20)
  //   0x24..0x40: case targets (valid blrs)
  //   0x80..0xA0: jump table with 8 valid executable pointers (to prove bounds caps at 4, not 8/256)
  constexpr uint32_t kTableAddr = kBase + 0x80;
  const uint16_t tblLo = static_cast<uint16_t>(kTableAddr & 0xFFFFu);
  const uint16_t tblHi = static_cast<uint16_t>((kTableAddr >> 16) + ((tblLo & 0x8000u) ? 1 : 0));

  std::vector<uint32_t> words(0x40, kBlr);
  words[0] = Cmpli(0, 3, 3);                // cmplwi cr0, r3, 3 (4 cases)
  words[1] = Bgt(0, 0x24);                  // bgt cr0, default
  words[2] = Rlwinm(3, 3, 0, 24, 31);       // clrlwi r3, r3, 24 (implicit 256)
  words[3] = Rlwinm(10, 3, 2, 0, 29);       // rlwinm r10, r3, 2, 0, 29 (before lis/addi!)
  words[4] = Lis(11, tblHi);                // lis r11, tbl@ha
  words[5] = Addi(11, 11, int16_t(tblLo));  // addi r11, r11, tbl@l
  words[6] = Lwzx(10, 10, 11);              // lwzx r10, r10(idx), r11(tbl)
  words[7] = Mtctr(10);
  words[8] = kBctr;

  for (uint32_t i = 0; i < 8; ++i)
    words[0x20 + i] = kBase + 0x28 + i * 4;

  std::vector<uint8_t> data;
  for (uint32_t w : words)
    AppendBE32(data, w);

  TestModule module;
  module.Load(kBase, data.data(), data.size());
  BinaryView view = BinaryView::fromModule(module);
  FunctionScanner scanner(view);

  auto jt = scanner.detect_jump_table(kBase + 8 * 4);
  REQUIRE(jt.has_value());
  CHECK(jt->indexRegister == 3);
  CHECK(jt->tableAddress == kTableAddr);
  CHECK(jt->targets.size() == 4);
}

TEST_CASE("FunctionScanner supports 2-case cmp_imm==1 jump tables and lwzx after lis/addi",
          "[codegen][scanner]") {
  constexpr uint32_t kTableAddr = kBase + 0x80;
  const uint16_t tblLo = static_cast<uint16_t>(kTableAddr & 0xFFFFu);
  const uint16_t tblHi = static_cast<uint16_t>((kTableAddr >> 16) + ((tblLo & 0x8000u) ? 1 : 0));

  std::vector<uint32_t> words(0x40, kBlr);
  words[0] = Cmpli(6, 5, 1);                // cmplwi cr6, r5, 1 (2 cases)
  words[1] = Bgt(6, 0x20);                  // bgt cr6, default
  words[2] = Lis(11, tblHi);                // lis r11, tbl@ha
  words[3] = Addi(11, 11, int16_t(tblLo));  // addi r11, r11, tbl@l
  words[4] = Rlwinm(10, 5, 2, 0, 29);       // rlwinm r10, r5, 2, 0, 29 (after lis/addi)
  words[5] = Lwzx(10, 10, 11);              // lwzx r10, r10(idx), r11(tbl)
  words[6] = Mtctr(10);
  words[7] = kBctr;

  for (uint32_t i = 0; i < 6; ++i)
    words[0x20 + i] = kBase + 0x24 + i * 4;

  std::vector<uint8_t> data;
  for (uint32_t w : words)
    AppendBE32(data, w);

  TestModule module;
  module.Load(kBase, data.data(), data.size());
  BinaryView view = BinaryView::fromModule(module);
  FunctionScanner scanner(view);

  auto jt = scanner.detect_jump_table(kBase + 7 * 4);
  REQUIRE(jt.has_value());
  CHECK(jt->indexRegister == 5);
  CHECK(jt->tableAddress == kTableAddr);
  CHECK(jt->targets.size() == 2);
}
