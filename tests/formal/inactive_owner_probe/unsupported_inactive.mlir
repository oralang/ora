module {
  func.func @helper() attributes {ora.visibility = "private", ora.source_module_path = "unsupported.ora", ora.source_owner_key = "module/function:helper", ora.source_template_activation = "runtime_body"} {
    %v = "probe.unsupported_predicate"() : () -> i1
    "ora.requires"(%v) : (i1) -> ()
    func.return
  }
  func.func @run() attributes {ora.visibility = "pub"} {
    func.return
  }
}
