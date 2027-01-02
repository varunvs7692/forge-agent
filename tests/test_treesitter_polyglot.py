"""Unit tests for Go, Rust, and Java Tree-sitter RepoMap, retrieval, and audit support."""

from __future__ import annotations

from pathlib import Path

from forge_agent.core.models import RetrievalMode
from forge_agent.retrieval.hybrid_retriever import HybridCodeRetriever
from forge_agent.retrieval.treesitter_map import build_polyglot_pagerank_map
from forge_agent.toolkit import audit_workspace, locate_relevant_files


def test_go_symbol_extraction_and_pagerank_edges(tmp_path: Path) -> None:
    (tmp_path / "ledger.go").write_text(
        "package billing\n\n"
        "type InvoiceRecord struct {\n"
        "    AmountCents int\n"
        "}\n\n"
        "func (inv InvoiceRecord) SettleInvoice() int {\n"
        "    return inv.AmountCents\n"
        "}\n\n"
        "func ComputeInvoiceTax(amount int) int {\n"
        "    return amount / 10\n"
        "}\n",
        encoding="utf-8",
    )
    (tmp_path / "handler.go").write_text(
        "package billing\n\n"
        "func HandleCheckout(inv InvoiceRecord) int {\n"
        "    return inv.SettleInvoice() + ComputeInvoiceTax(100)\n"
        "}\n",
        encoding="utf-8",
    )

    pmap = build_polyglot_pagerank_map(tmp_path)
    assert pmap.languages_detected == ["go"]
    ledger_syms = {(s.name, s.kind) for s in pmap.symbols_by_file["ledger.go"]}
    assert ("InvoiceRecord", "type_spec") in ledger_syms
    assert ("SettleInvoice", "method_declaration") in ledger_syms
    assert ("ComputeInvoiceTax", "function_declaration") in ledger_syms
    # Wrapper type_declaration should NOT appear as a separate symbol without a name.
    assert all(s.kind != "type_declaration" for s in pmap.symbols_by_file["ledger.go"])
    assert any(u == "handler.go" and v == "ledger.go" and w >= 2 for u, v, w in pmap.edges)
    assert pmap.pagerank_scores["ledger.go"] > pmap.pagerank_scores["handler.go"]


def test_rust_symbol_extraction_and_impl_edge_reference(tmp_path: Path) -> None:
    (tmp_path / "domain.rs").write_text(
        "pub mod accounting {\n"
        "    pub type Cents = i64;\n"
        "    pub enum BillingState { Open, Settled }\n"
        "    pub trait Payable { fn total_cents(&self) -> Cents; }\n"
        "    pub struct LedgerAccount { pub balance: Cents }\n"
        "    impl LedgerAccount {\n"
        "        pub fn apply_credit(&mut self, delta: Cents) -> Cents {\n"
        "            self.balance += delta;\n"
        "            self.balance\n"
        "        }\n"
        "    }\n"
        "    pub fn create_ledger(initial: Cents) -> LedgerAccount {\n"
        "        LedgerAccount { balance: initial }\n"
        "    }\n"
        "}\n",
        encoding="utf-8",
    )
    (tmp_path / "runner.rs").write_text(
        "use crate::domain::accounting::{create_ledger, LedgerAccount};\n\n"
        "pub fn run_settlement() -> i64 {\n"
        "    let mut acc: LedgerAccount = create_ledger(500);\n"
        "    acc.apply_credit(250)\n"
        "}\n",
        encoding="utf-8",
    )

    pmap = build_polyglot_pagerank_map(tmp_path)
    assert pmap.languages_detected == ["rust"]
    domain_syms = {(s.name, s.kind) for s in pmap.symbols_by_file["domain.rs"]}
    assert ("accounting", "mod_item") in domain_syms
    assert ("Cents", "type_item") in domain_syms
    assert ("BillingState", "enum_item") in domain_syms
    assert ("Payable", "trait_item") in domain_syms
    assert ("LedgerAccount", "struct_item") in domain_syms
    assert ("apply_credit", "function_item") in domain_syms
    assert ("create_ledger", "function_item") in domain_syms
    # impl_item must NOT claim ownership of LedgerAccount.
    assert all(s.kind != "impl_item" for s in pmap.symbols_by_file["domain.rs"])
    assert any(u == "runner.rs" and v == "domain.rs" and w >= 2 for u, v, w in pmap.edges)
    assert pmap.pagerank_scores["domain.rs"] > pmap.pagerank_scores["runner.rs"]


def test_java_symbol_extraction_and_cross_file_edges(tmp_path: Path) -> None:
    (tmp_path / "OrderModel.java").write_text(
        "public class OrderModel {\n"
        "    public interface DiscountPolicy { int apply(int cents); }\n"
        "    public enum OrderStatus { PENDING, PAID }\n"
        "    public record LineItem(String sku, int cents) {}\n"
        "    public OrderModel() {}\n"
        "    public int computeSubtotal(LineItem item) {\n"
        "        return item.cents();\n"
        "    }\n"
        "}\n",
        encoding="utf-8",
    )
    (tmp_path / "OrderController.java").write_text(
        "public class OrderController {\n"
        "    public int handleRequest(OrderModel model, OrderModel.LineItem item) {\n"
        "        return model.computeSubtotal(item);\n"
        "    }\n"
        "}\n",
        encoding="utf-8",
    )

    pmap = build_polyglot_pagerank_map(tmp_path)
    assert pmap.languages_detected == ["java"]
    model_syms = {(s.name, s.kind) for s in pmap.symbols_by_file["OrderModel.java"]}
    assert ("OrderModel", "class_declaration") in model_syms
    assert ("OrderModel", "constructor_declaration") in model_syms
    assert ("DiscountPolicy", "interface_declaration") in model_syms
    assert ("OrderStatus", "enum_declaration") in model_syms
    assert ("LineItem", "record_declaration") in model_syms
    assert ("computeSubtotal", "method_declaration") in model_syms
    assert any(
        u == "OrderController.java" and v == "OrderModel.java" and w >= 2
        for u, v, w in pmap.edges
    )


def test_hybrid_retriever_and_audit_scan_go_rust_java(tmp_path: Path) -> None:
    (tmp_path / "rate_limiter.go").write_text(
        "package net\nfunc EnforceRateLimit(rps int) bool { return rps > 0 }\n",
        encoding="utf-8",
    )
    (tmp_path / "token_bucket.rs").write_text(
        "pub struct TokenBucket { pub tokens: u64 }\n"
        "pub fn refill_bucket(tb: &mut TokenBucket) { tb.tokens += 1; }\n",
        encoding="utf-8",
    )
    (tmp_path / "BillingGateway.java").write_text(
        "public class BillingGateway {\n"
        "    public String chargeCustomer() { return \"ok\"; }\n"
        "}\n",
        encoding="utf-8",
    )

    ret = HybridCodeRetriever(tmp_path)
    go_hits = ret.search("EnforceRateLimit rps", mode=RetrievalMode.HYBRID_RRF, top_k=3)
    assert go_hits and go_hits[0].path == "rate_limiter.go"
    assert "EnforceRateLimit" in go_hits[0].matched_symbols

    rs_hits = ret.search("TokenBucket refill_bucket", mode=RetrievalMode.HYBRID_RRF, top_k=3)
    assert rs_hits and rs_hits[0].path == "token_bucket.rs"
    assert "TokenBucket" in rs_hits[0].matched_symbols

    java_hits = locate_relevant_files(tmp_path, "BillingGateway chargeCustomer", top_k=3)
    assert java_hits and java_hits[0]["path"] == "BillingGateway.java"

    clean_report = audit_workspace(tmp_path, include_tests=True)
    assert clean_report.files_scanned == 3
    assert set(clean_report.languages_detected) == {"go", "java", "rust"}
    assert clean_report.high_risk_count == 0
    assert clean_report.warning_count == 0

    fake_tok = "ghp_" + "AbCdEf0123456789GhIjKlMn"
    (tmp_path / "leak.go").write_text(
        f'package main\nconst apiToken = "{fake_tok}"\n',
        encoding="utf-8",
    )
    dirty_report = audit_workspace(tmp_path, include_tests=True)
    assert dirty_report.files_scanned == 4
    assert dirty_report.high_risk_count == 1
    assert dirty_report.findings[0].path == "leak.go"
    assert dirty_report.findings[0].rule == "hardcoded_secret"
