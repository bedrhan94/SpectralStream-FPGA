# bv_lib.tcl - System Console helpers for rtl/bv_harness.sv (sourced by every board experiment script).
# Host time: [clock clicks -microseconds] (Tcl high-resolution counter; on Windows QueryPerformanceCounter based).
# FPGA time: the harness timebase (CSR 10 / 11, core clock cycles), and the per-frame hardware counters.
set m [lindex [get_service_paths master] 0]
open_service master $m
set RES [open "res.txt" w]
proc out {args} { global RES; puts $RES [join $args " "]; flush $RES }
proc now {} { return [clock clicks -microseconds] }
proc rd {a} { global m; return [expr {[lindex [master_read_32 $m $a 1] 0] + 0}] }
proc rdn {a n} {
  global m
  set o {}
  foreach v [master_read_32 $m $a $n] { lappend o [expr {$v + 0}] }
  return $o
}
proc wr {a v} { global m; master_write_32 $m $a $v }
proc wrn {a vals} { global m; master_write_32 $m $a $vals }
proc loadu32 {fn} {
  set h [open $fn rb]
  fconfigure $h -translation binary
  set d [read $h]
  close $h
  binary scan $d iu* v
  return $v
}
# 64-bit timebase: reading TB_LO latches TB_HI
proc tb {} { set lo [rd 0x28]; set hi [rd 0x2C]; return [expr {($hi << 32) | $lo}] }
proc wait_done {target tmo_ms} {
  set t0 [clock milliseconds]
  while {[rd 0x34] < $target} {
    if {[clock milliseconds] - $t0 > $tmo_ms} { return 0 }
  }
  return 1
}
# write a list of 32-bit values to the data window in chunks that stay inside its 1 MiB address range
proc send_vals {vals} {
  global m
  set n [llength $vals]
  for {set i 0} {$i < $n} {incr i 262144} {
    master_write_32 $m 0x100000 [lrange $vals $i [expr {$i + 262143}]]
  }
}
# bulk transfers through files (System Console reads / writes the file itself: ~1.6 MB/s on this link, against
# ~0.04 MB/s for Tcl lists; measured by the link experiment). A data file must not exceed the 1 MiB window.
proc send_file {fn} { global m; master_write_from_file $m $fn 0x100000 }
proc read_file {fn addr nbytes} { global m; master_read_to_file $m $fn $addr $nbytes }
