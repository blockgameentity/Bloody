# Minimal pure-SQL SQLite tester.tcl subset for Tcl 8.6.
# Communicates with sql_bridge via binary-safe length-prefixed stdin/stdout framing.
# Upstream .test files are executed as trusted Tcl scripts inside --workdir.

namespace eval ::bs {
    variable bridge ""
    variable lib ""
    variable workdir ""
    variable mode "bsqlite"
    variable relax_errmsg 0
    variable ch ""
    variable handles
    array set handles {}
    variable nullval
    array set nullval {}
    variable caps
    array set caps {}
    variable in_neg_ifcapable 0
    variable last_catchsql_valid 0
    variable last_catchsql_val ""
    variable pass 0
    variable fail 0
    variable skip_api 0
    variable skip_sql 0
    variable skip_cap 0
    variable skip_eqp 0
    variable skip_setup 0
    variable err_msg_diff 0
    variable version ""
    variable sourceid ""
    variable bridge_failed 0
    variable bridge_reported 0
    variable bridge_err_msg ""
}

proc ::bs::die {msg} {
    puts stderr "tester_compat.tcl: $msg"
    exit 2
}

proc ::bs::init_caps {mode} {
    variable caps
    array unset caps
    set common_on {
        subquery compound trigger foreignkey view wal check cast altertable
        upsert returning strict json1 conflict bloblit cte tclvar datetime
        integrityck floatingpoint like_opt windowfunc
    }
    set common_off {
        auth incrblob shared_cache session stat4 debug memorymanage progress
        trace capi3c icu load_ext lookaside codec fts3_parenthesis
    }
    foreach c $common_on { set caps($c) 1 }
    foreach c $common_off { set caps($c) 0 }
    if {$mode eq "stock"} {
        foreach c {
            attach tempdb explain vacuum autoinc utf16 utf16le utf16be
            reindex analyze fts3 fts4 fts5 rtree vtab schema_pragmas pager_pragmas
            deprecated legacyfileformat subjournal secure_delete
        } {
            set caps($c) 1
        }
    } elseif {$mode eq "bsqlite"} {
        foreach c {
            attach tempdb explain vacuum autoinc utf16 utf16le utf16be
            reindex analyze fts3 fts4 fts5 rtree vtab schema_pragmas pager_pragmas
            deprecated legacyfileformat subjournal secure_delete
        } {
            set caps($c) 0
        }
    } else {
        ::bs::die "invalid --mode: $mode (expected stock or bsqlite)"
    }
}

proc ::bs::bridge_err {reason msg} {
    variable bridge_failed
    variable bridge_err_msg
    if {!$bridge_failed} {
        set bridge_failed 1
        set bridge_err_msg $msg
    }
    return -code error -errorcode [list BS_BRIDGE_ERR $reason] $msg
}

proc ::bs::send_line {line} {
    variable ch
    variable bridge_failed
    if {$ch eq "" || $bridge_failed} {
        ::bs::bridge_err closed "sql_bridge is unavailable"
    }
    if {[catch {puts $ch $line} err]} {
        ::bs::bridge_err write "sql_bridge write failed: $err"
    }
}

proc ::bs::send_blob {str} {
    variable ch
    variable bridge_failed
    if {$ch eq "" || $bridge_failed} {
        ::bs::bridge_err closed "sql_bridge is unavailable"
    }
    set bytes [encoding convertto utf-8 $str]
    if {[catch {
        puts $ch [string length $bytes]
        if {[string length $bytes] > 0} {
            puts -nonewline $ch $bytes
        }
        puts $ch ""
    } err]} {
        ::bs::bridge_err write "sql_bridge write failed: $err"
    }
}

proc ::bs::flush_bridge {} {
    variable ch
    variable bridge_failed
    if {$ch eq "" || $bridge_failed} {
        ::bs::bridge_err closed "sql_bridge is unavailable"
    }
    if {[catch {flush $ch} err]} {
        ::bs::bridge_err flush "sql_bridge flush failed: $err"
    }
}

proc ::bs::recv_line {} {
    variable ch
    variable bridge_failed
    if {$ch eq "" || $bridge_failed} {
        ::bs::bridge_err closed "sql_bridge is unavailable"
    }
    if {[catch {gets $ch line} n]} {
        ::bs::bridge_err read "sql_bridge read failed: $n"
    }
    if {$n < 0} {
        ::bs::bridge_err eof "sql_bridge closed pipe unexpectedly"
    }
    return $line
}

proc ::bs::recv_blob {} {
    variable ch
    set len [::bs::recv_line]
    if {![string is integer -strict $len] || $len < 0} {
        ::bs::bridge_err protocol "sql_bridge protocol error: bad length '$len'"
    }
    set bytes ""
    if {$len > 0} {
        if {[catch {read $ch $len} bytes]} {
            ::bs::bridge_err read "sql_bridge read failed: $bytes"
        }
        if {[string length $bytes] != $len} {
            ::bs::bridge_err eof "sql_bridge protocol error: truncated frame"
        }
    }
    if {[catch {read $ch 1} term]} {
        ::bs::bridge_err read "sql_bridge read failed: $term"
    }
    if {$term ne "\n"} {
        ::bs::bridge_err protocol "sql_bridge protocol error: missing frame terminator"
    }
    return [encoding convertfrom utf-8 $bytes]
}

proc ::bs::start_bridge {} {
    variable bridge
    variable lib
    variable ch
    variable version
    variable sourceid
    if {[catch {open [list |$bridge $lib] r+} ch]} {
        set err $ch
        set ch ""
        ::bs::bridge_err start "sql_bridge start failed: $err"
    }
    fconfigure $ch -translation binary -encoding binary -buffering full
    ::bs::send_line "VERSION"
    ::bs::flush_bridge
    set hdr [::bs::recv_line]
    if {$hdr ne "OK"} {
        ::bs::bridge_err protocol "sql_bridge VERSION failed: $hdr"
    }
    set version [::bs::recv_blob]
    set sourceid [::bs::recv_blob]
}

proc ::bs::stop_bridge {} {
    variable ch
    variable bridge_failed
    variable bridge_reported
    if {$ch eq ""} return
    set c $ch
    set ch ""
    if {!$bridge_failed} {
        catch {
            puts $c "QUIT"
            flush $c
            gets $c
        }
    }
    if {[catch {close $c} close_err close_opts]} {
        set cec [::bs::errorcode 1 $close_opts]
        set kind [lindex $cec 0]
        if {$kind eq "CHILDSTATUS" || $kind eq "CHILDKILLED"} {
            if {!$bridge_reported} {
                set bridge_reported 1
                incr ::bs::fail
                puts "FAIL bridge_teardown: $close_err ($cec)"
            } else {
                puts "NOTE bridge_teardown: $close_err ($cec)"
            }
        }
    }
}

proc ::bs::expect_ok {} {
    set hdr [::bs::recv_line]
    if {$hdr eq "OK"} {
        return ""
    }
    if {[string match "OK *" $hdr]} {
        return [string range $hdr 3 end]
    }
    if {[string match "ERR *" $hdr]} {
        set code [string range $hdr 4 end]
        set msg [::bs::recv_blob]
        return -code error -errorcode [list BS_SQL_ERR $code] $msg
    }
    ::bs::bridge_err protocol "sql_bridge protocol error: unexpected reply '$hdr'"
}

proc ::bs::skip {reason msg} {
    return -code error -errorcode [list BS_SKIP $reason] $msg
}

proc ::bs::record_skip {reason} {
    variable skip_api
    variable skip_sql
    variable skip_cap
    variable skip_eqp
    variable skip_setup
    switch -- $reason {
        unsupported_tcl_api     { incr skip_api }
        unsupported_sql_feature { incr skip_sql }
        ifcapable               { incr skip_cap }
        eqp_plan_format         { incr skip_eqp }
        missing_file_or_setup   { incr skip_setup }
        default                 { incr skip_api }
    }
}

proc ::bs::classify_err {msg} {
    if {[string match "*unsupported SQLite feature*" $msg]} {
        return "unsupported_sql_feature"
    }
    if {[string match "*bsqlite:*is not supported*" $msg]} {
        return "unsupported_tcl_api"
    }
    return ""
}

proc ::bs::collect_binds {sql level} {
    set seen {}
    set binds {}
    foreach {full name} [regexp -all -inline {[$:@]([A-Za-z_:][A-Za-z0-9_:]*(?:\([^()]*\))?)} $sql] {
        if {[dict exists $seen $name]} continue
        dict set seen $name 1
        if {[uplevel $level [list array exists $name]]} continue
        if {[uplevel $level [list info exists $name]]} {
            set val [uplevel $level [list set $name]]
            if {[regexp {^-?(0|[1-9][0-9]*)$} $val] && [string is wideinteger -strict $val]} {
                set kind "I"
            } elseif {[regexp {^-?(0|[1-9][0-9]*)(?:\.[0-9]+(?:[eE][+-]?[0-9]+)?|[eE][+-]?[0-9]+)$} $val]} {
                set kind "D"
            } else {
                set kind "T"
            }
            lappend binds $kind $name $val
        }
    }
    return $binds
}

proc ::bs::errorcode {rc opts} {
    if {$rc == 1 && [dict exists $opts -errorcode]} {
        return [dict get $opts -errorcode]
    }
    return ""
}

proc ::bs::is_bridge_err {rc opts} {
    return [expr {[lindex [::bs::errorcode $rc $opts] 0] eq "BS_BRIDGE_ERR"}]
}

proc ::bs::prop_opts {rc opts} {
    if {$rc == 2} {
        set lvl [expr {[dict exists $opts -level] ? [dict get $opts -level] : 1}]
        dict set opts -level [expr {$lvl + 1}]
        return $opts
    }
    if {$rc == 3 || $rc == 4} {
        return [list -code $rc -level 1]
    }
    return $opts
}

proc ::bs::eval_sql {id mode sql level} {
    variable ch
    variable nullval
    set ::bs::last_catchsql_valid 0
    set nv ""
    if {[info exists nullval($id)]} { set nv $nullval($id) }
    set binds [::bs::collect_binds $sql [expr {$level + 1}]]
    set nbinds [expr {[llength $binds] / 3}]
    if {$nbinds > 0} {
        ::bs::send_line "EVAL_BIND"
        ::bs::send_line "$mode $nbinds"
    } else {
        ::bs::send_line "EVAL"
        ::bs::send_line "$mode"
    }
    ::bs::send_blob $id
    ::bs::send_blob $nv
    foreach {k n v} $binds {
        ::bs::send_line $k
        ::bs::send_blob $n
        ::bs::send_blob $v
    }
    ::bs::send_blob $sql
    ::bs::flush_bridge
    set count [::bs::expect_ok]
    if {![string is wideinteger -strict $count] || $count < 0} {
        ::bs::bridge_err protocol "sql_bridge protocol error: bad count '$count'"
    }
    if {$mode == 0} {
        set out {}
        for {set i 0} {$i < $count} {incr i} {
            lappend out [::bs::recv_blob]
        }
        return $out
    }
    set rows {}
    for {set r 0} {$r < $count} {incr r} {
        set ncols [::bs::recv_line]
        if {![string is integer -strict $ncols] || $ncols < 0} {
            ::bs::bridge_err protocol "sql_bridge protocol error: bad column count '$ncols'"
        }
        set cols {}
        set vals {}
        for {set c 0} {$c < $ncols} {incr c} { lappend cols [::bs::recv_blob] }
        for {set c 0} {$c < $ncols} {incr c} { lappend vals [::bs::recv_blob] }
        lappend rows [list $cols $vals]
    }
    return $rows
}

proc ::bs::db_dispatch {id sub args} {
    variable ch
    variable handles
    variable nullval
    variable version
    switch -- $sub {
        eval {
            set argc [llength $args]
            if {$argc == 1} {
                return [::bs::eval_sql $id 0 [lindex $args 0] 2]
            } elseif {$argc == 2} {
                set rows [::bs::eval_sql $id 1 [lindex $args 0] 2]
                set body [lindex $args 1]
                foreach row $rows {
                    lassign $row cols vals
                    foreach c $cols v $vals {
                        uplevel 1 [list set $c $v]
                    }
                    set rc [catch {uplevel 1 $body} res opts]
                    if {$rc == 3} break
                    if {$rc == 4} continue
                    if {$rc != 0} { return -options [::bs::prop_opts $rc $opts] $res }
                }
                return ""
            } elseif {$argc == 3} {
                set rows [::bs::eval_sql $id 1 [lindex $args 0] 2]
                set arr [lindex $args 1]
                set body [lindex $args 2]
                foreach row $rows {
                    lassign $row cols vals
                    uplevel 1 [list array unset $arr]
                    uplevel 1 [list set "${arr}(*)" $cols]
                    foreach c $cols v $vals {
                        uplevel 1 [list set "${arr}($c)" $v]
                    }
                    set rc [catch {uplevel 1 $body} res opts]
                    if {$rc == 3} break
                    if {$rc == 4} continue
                    if {$rc != 0} { return -options [::bs::prop_opts $rc $opts] $res }
                }
                return ""
            } else {
                error "wrong # args: should be \"$id eval sql ?array? ?script?\""
            }
        }
        one - onecolumn {
            if {[llength $args] != 1} { error "wrong # args: should be \"$id onecolumn sql\"" }
            set res [::bs::eval_sql $id 0 [lindex $args 0] 2]
            return [expr {[llength $res] > 0 ? [lindex $res 0] : ""}]
        }
        exists {
            if {[llength $args] != 1} { error "wrong # args: should be \"$id exists sql\"" }
            set rows [::bs::eval_sql $id 1 [lindex $args 0] 2]
            return [expr {[llength $rows] > 0 ? 1 : 0}]
        }
        close {
            if {[info exists handles($id)]} {
                ::bs::send_line "CLOSE"
                ::bs::send_blob $id
                ::bs::flush_bridge
                ::bs::expect_ok
                unset handles($id)
            }
            unset -nocomplain nullval($id)
            if {[namespace which -command ::$id] ne ""} {
                rename ::$id ""
            }
            return ""
        }
        changes {
            ::bs::send_line "CHANGES"; ::bs::send_blob $id; ::bs::flush_bridge
            return [::bs::expect_ok]
        }
        total_changes {
            ::bs::send_line "TOTAL_CHANGES"; ::bs::send_blob $id; ::bs::flush_bridge
            return [::bs::expect_ok]
        }
        last_insert_rowid {
            ::bs::send_line "LAST_ROWID"; ::bs::send_blob $id; ::bs::flush_bridge
            return [::bs::expect_ok]
        }
        errorcode {
            ::bs::send_line "ERRCODE"; ::bs::send_blob $id; ::bs::flush_bridge
            return [::bs::expect_ok]
        }
        errmsg {
            ::bs::send_line "ERRMSG"; ::bs::send_blob $id; ::bs::flush_bridge
            ::bs::expect_ok
            return [::bs::recv_blob]
        }
        version {
            return $version
        }
        null - nullvalue {
            if {[llength $args] == 1} {
                set nullval($id) [lindex $args 0]
            } elseif {[llength $args] > 1} {
                error "wrong # args: should be \"$id nullvalue ?value?\""
            }
            return [expr {[info exists nullval($id)] ? $nullval($id) : ""}]
        }
        timeout {
            if {[llength $args] != 1} { error "wrong # args: should be \"$id timeout ms\"" }
            set ms [lindex $args 0]
            if {![regexp {\A-?[0-9]+\Z} $ms]} { error "expected integer timeout: $ms" }
            ::bs::eval_sql $id 0 "PRAGMA busy_timeout = $ms" 2
            return ""
        }
        func - function - collate - collation_needed - authorizer - trace -
        trace_v2 - profile - progress - backup - restore - incrblob -
        update_hook - commit_hook - rollback_hook - wal_hook - unlock_notify -
        enable_load_extension - config - testcontrol - cache - status - copy -
        transaction - bind_fallback - deserialize - serialize - busy -
        preupdate - rekey - key - complete - wal_checkpoint {
            ::bs::skip unsupported_tcl_api "$id $sub is not supported"
        }
        default {
            error "unknown subcommand \"$sub\" for database handle \"$id\""
        }
    }
}

proc ::sqlite3 {cmd filename args} {
    set ro 0
    set i 0
    while {$i < [llength $args]} {
        set opt [lindex $args $i]
        incr i
        if {$i >= [llength $args]} {
            ::bs::skip unsupported_tcl_api "sqlite3 option $opt missing argument"
        }
        set val [lindex $args $i]
        incr i
        switch -- $opt {
            -readonly {
                if {![string is boolean -strict $val]} {
                    error "expected boolean value for sqlite3 -readonly but got \"$val\""
                }
                set ro [expr {[string is true -strict $val] ? 1 : 0}]
            }
            -create {
                if {![string is true -strict $val]} {
                    ::bs::skip unsupported_tcl_api "sqlite3 -create $val is not supported"
                }
            }
            -uri {
                if {[string is true -strict $val]} {
                    ::bs::skip unsupported_tcl_api "sqlite3 -uri $val is not supported"
                }
            }
            -nomutex - -fullmutex {}
            default { ::bs::skip unsupported_tcl_api "sqlite3 option $opt is not supported" }
        }
    }
    if {[info exists ::bs::handles($cmd)]} {
        set crc [catch {$cmd close} cres copts]
        if {[::bs::is_bridge_err $crc $copts]} { return -options $copts $cres }
    }
    ::bs::send_line [expr {$ro ? "OPEN_RO" : "OPEN"}]
    ::bs::send_blob $cmd
    ::bs::send_blob $filename
    ::bs::flush_bridge
    ::bs::expect_ok
    set ::bs::handles($cmd) 1
    set ::bs::nullval($cmd) ""
    interp alias {} ::$cmd {} ::bs::db_dispatch $cmd
    return $cmd
}

proc ::forcedelete {args} {
    foreach f $args {
        file delete -force -- $f
    }
}

proc ::reset_db {} {
    if {[info exists ::bs::handles(db)]} {
        set crc [catch {db close} cres copts]
        if {[::bs::is_bridge_err $crc $copts]} { return -options $copts $cres }
    }
    forcedelete test.db test.db-journal test.db-wal test.db-shm
    sqlite3 db test.db
}

proc ::drop_all_tables {{db db}} {
    set fk [catch {$db onecolumn {PRAGMA foreign_keys}} fkval fkopts]
    if {[::bs::is_bridge_err $fk $fkopts]} { return -options $fkopts $fkval }
    set orc [catch {$db eval {PRAGMA foreign_keys = OFF}} ores oopts]
    if {[::bs::is_bridge_err $orc $oopts]} { return -options $oopts $ores }
    foreach {type name} [$db eval {SELECT type, name FROM sqlite_master WHERE name NOT LIKE 'sqlite_%' AND type IN ('view','table')}] {
        set dq [format %c 34]; set q "${dq}[string map [list $dq $dq$dq] $name]${dq}"
        if {$type eq "view"} {
            $db eval "DROP VIEW IF EXISTS $q"
        } else {
            $db eval "DROP TABLE IF EXISTS $q"
        }
    }
    if {$fk == 0 && $fkval ne ""} {
        set rrc [catch {$db eval "PRAGMA foreign_keys = $fkval"} rres ropts]
        if {[::bs::is_bridge_err $rrc $ropts]} { return -options $ropts $rres }
    }
}

proc ::capable {expr_str} {
    set out ""
    set i 0
    set n [string length $expr_str]
    while {$i < $n} {
        set c [string index $expr_str $i]
        if {$c eq " " || $c eq "\t" || $c eq "\n" || $c eq "\r" || $c eq "(" || $c eq ")" || $c eq "!"} {
            append out $c
            incr i
        } elseif {$c eq "&" && [string index $expr_str [expr {$i + 1}]] eq "&"} {
            append out "&&"
            incr i 2
        } elseif {$c eq "|" && [string index $expr_str [expr {$i + 1}]] eq "|"} {
            append out "||"
            incr i 2
        } elseif {[regexp -start $i {\A[A-Za-z0-9_]+} $expr_str tok]} {
            set v [expr {[info exists ::bs::caps($tok)] ? $::bs::caps($tok) : 0}]
            append out $v
            incr i [string length $tok]
        } else {
            return 0
        }
    }
    if {[string trim $out] eq ""} { return 0 }
    if {![regexp {\A[01&|!() \t\r\n]+\Z} $out]} { return 0 }
    if {[catch {expr $out} val]} { return 0 }
    return [expr {$val ? 1 : 0}]
}

proc ::bs::is_finish_guard {body} {
    set code ""
    foreach line [split $body "\n"] {
        set t [string trim $line]
        if {$t eq "" || [string index $t 0] eq "#"} continue
        append code $t "\n"
    }
    return [regexp {\A\s*finish_test\s*(?:[;\n]\s*(?:return\s*)?)*\Z} $code]
}

proc ::ifcapable {expr_str body args} {
    set has_else 0
    set else_body ""
    if {[llength $args] == 2 && [lindex $args 0] eq "else"} {
        set has_else 1
        set else_body [lindex $args 1]
    } elseif {[llength $args] != 0} {
        error "wrong # args: should be \"ifcapable expr body ?else body?\""
    }
    if {[capable $expr_str]} {
        set is_neg [expr {[string index [string trimleft $expr_str] 0] eq "!"}]
        if {$is_neg} { incr ::bs::in_neg_ifcapable }
        set rc [catch {uplevel 1 $body} res opts]
        if {$is_neg} { incr ::bs::in_neg_ifcapable -1 }
        return -options [::bs::prop_opts $rc $opts] $res
    } elseif {$has_else} {
        set rc [catch {uplevel 1 $else_body} res opts]
        return -options [::bs::prop_opts $rc $opts] $res
    } else {
        if {![::bs::is_finish_guard $body]} {
            incr ::bs::skip_cap
        }
        return ""
    }
}

proc ::execsql {sql {db db}} {
    return [uplevel 1 [list $db eval $sql]]
}

proc ::execsql2 {sql {db db}} {
    set rows [::bs::eval_sql $db 1 $sql 2]
    set out {}
    foreach row $rows {
        lassign $row cols vals
        array unset data
        foreach c $cols v $vals { set data($c) $v }
        foreach c $cols { lappend out $c $data($c) }
    }
    return $out
}

proc ::catchsql {sql {db db}} {
    set ::bs::last_catchsql_valid 0
    set rc [catch {uplevel 1 [list $db eval $sql]} res opts]
    if {$rc == 0} {
        set ::bs::last_catchsql_valid 0
        return [list 0 $res]
    }
    if {$rc == 2 || $rc == 3 || $rc == 4} {
        return -options [::bs::prop_opts $rc $opts] $res
    }
    set ec [::bs::errorcode $rc $opts]
    if {[lindex $ec 0] ne "BS_SQL_ERR"} {
        return -options $opts $res
    }
    set out [list 1 $res]
    set ::bs::last_catchsql_valid 1
    set ::bs::last_catchsql_val $out
    return $out
}

proc ::bs::match_expected {got expected} {
    set n [string length $expected]
    if {$n >= 2 && [string index $expected 0] eq "/" && [string index $expected end] eq "/"} {
        return [regexp -- [string range $expected 1 end-1] $got]
    }
    if {$n >= 3 && [string range $expected 0 1] eq "~/" && [string index $expected end] eq "/"} {
        return [expr {![regexp -- [string range $expected 2 end-1] $got]}]
    }
    return [expr {[string compare $got $expected] == 0}]
}

proc ::bs::is_regex {expected} {
    set n [string length $expected]
    if {$n >= 2 && [string index $expected 0] eq "/" && [string index $expected end] eq "/"} { return 1 }
    if {$n >= 3 && [string range $expected 0 1] eq "~/" && [string index $expected end] eq "/"} { return 1 }
    return 0
}

proc ::bs::check_result {name got expected from_catch} {
    if {[::bs::match_expected $got $expected]} {
        incr ::bs::pass
        return
    }
    if {$from_catch && [string is list $got] && [llength $got] == 2 && [lindex $got 0] eq "1"} {
        set kind [::bs::classify_err [lindex $got 1]]
        if {$kind ne ""} {
            ::bs::record_skip $kind
            return
        }
        if {$::bs::relax_errmsg && ![::bs::is_regex $expected] &&
            [string is list $expected] && [llength $expected] == 2 && [lindex $expected 0] eq "1"} {
            incr ::bs::err_msg_diff
            return
        }
    }
    incr ::bs::fail
    puts "FAIL $name: expected=[list $expected] got=[list $got]"
}

proc ::bs::run_test {name script expected is_catchsql} {
    if {$::bs::bridge_failed} {
        if {!$::bs::bridge_reported} {
            set ::bs::bridge_reported 1
            incr ::bs::fail
            puts "FAIL $name: bridge error=[list $::bs::bridge_err_msg]"
        }
        return -code error -errorcode [list BS_BRIDGE_ERR aborted] $::bs::bridge_err_msg
    }
    set ::bs::last_catchsql_valid 0
    set rc [catch {uplevel 1 $script} res opts]
    set was_catch $::bs::last_catchsql_valid
    set catch_val $::bs::last_catchsql_val
    set ::bs::last_catchsql_valid 0
    set ec [::bs::errorcode $rc $opts]
    if {[lindex $ec 0] eq "BS_BRIDGE_ERR" || $::bs::bridge_failed} {
        set bmsg [expr {$::bs::bridge_err_msg ne "" ? $::bs::bridge_err_msg : $res}]
        if {!$::bs::bridge_reported} {
            set ::bs::bridge_reported 1
            incr ::bs::fail
            puts "FAIL $name: bridge error=[list $bmsg]"
        }
        return -code error -errorcode [list BS_BRIDGE_ERR aborted] $bmsg
    }
    if {$rc == 3 || $rc == 4} {
        return -options [::bs::prop_opts $rc $opts] $res
    }
    if {$rc != 0 && $rc != 2} {
        if {$ec eq "BS_FINISH"} {
            return -options $opts $res
        }
        if {[lindex $ec 0] eq "BS_SKIP"} {
            ::bs::record_skip [lindex $ec 1]
            return
        }
        if {[lindex $ec 0] eq "BS_SQL_ERR"} {
            set kind [::bs::classify_err $res]
            if {$kind ne ""} {
                ::bs::record_skip $kind
                return
            }
        }
        incr ::bs::fail
        puts "FAIL $name: error=[list $res]"
        return
    }
    set from_catch [expr {$is_catchsql || ($was_catch && [string compare $res $catch_val] == 0)}]
    ::bs::check_result $name $res $expected $from_catch
}

proc ::do_test {name script expected} {
    set rc [catch {uplevel 1 [list ::bs::run_test $name $script $expected 0]} res opts]
    return -options [::bs::prop_opts $rc $opts] $res
}

proc ::bs::format_name {name} {
    if {[info exists ::testprefix] && $::testprefix ne "" && ![string match "${::testprefix}-*" $name]} {
        return "${::testprefix}-${name}"
    }
    return $name
}

proc ::do_execsql_test {args} {
    set db db
    if {[llength $args] >= 2 && [lindex $args 0] eq "-db"} {
        set db [lindex $args 1]
        set args [lrange $args 2 end]
    }
    if {[llength $args] == 2} {
        lassign $args name sql
        set expected ""
    } elseif {[llength $args] == 3} {
        lassign $args name sql expected
    } else {
        error "wrong # args: should be \"do_execsql_test ?-db db? name sql ?expected?\""
    }
    if {![::bs::is_regex $expected] && [string is list $expected]} {
        set expected [list {*}$expected]
    }
    set rc [catch {uplevel 1 [list ::bs::run_test [::bs::format_name $name] [list execsql $sql $db] $expected 0]} res opts]
    return -options [::bs::prop_opts $rc $opts] $res
}

proc ::execsql_test {args} {
    set rc [catch {uplevel 1 [list ::do_execsql_test {*}$args]} res opts]
    return -options [::bs::prop_opts $rc $opts] $res
}

proc ::do_catchsql_test {args} {
    set db db
    if {[llength $args] >= 2 && [lindex $args 0] eq "-db"} {
        set db [lindex $args 1]
        set args [lrange $args 2 end]
    }
    if {[llength $args] != 3} {
        error "wrong # args: should be \"do_catchsql_test ?-db db? name sql expected\""
    }
    lassign $args name sql expected
    if {![::bs::is_regex $expected] && [string is list $expected]} {
        set expected [list {*}$expected]
    }
    set rc [catch {uplevel 1 [list ::bs::run_test [::bs::format_name $name] [list catchsql $sql $db] $expected 1]} res opts]
    return -options [::bs::prop_opts $rc $opts] $res
}

proc ::do_eqp_test {args} {
    incr ::bs::skip_eqp
}

proc ::integrity_check {name {db db}} {
    uplevel 1 [list ::do_test [::bs::format_name $name] [list execsql {PRAGMA integrity_check} $db] ok]
}

proc ::set_test_counter {args} {
    if {[llength $args] == 1 && [lindex $args 0] eq "errors"} {
        return $::bs::fail
    }
    return ""
}

proc ::finish_test {} {
    if {$::bs::in_neg_ifcapable > 0} {
        incr ::bs::skip_cap
    }
    return -code error -errorcode BS_FINISH "finish_test"
}

foreach _bs_stub {
    permutation add_to_test optimization_control breakpoint test_restore
    do_faultsim_test do_malloc_test do_ioerr_test db_save db_save_and_close
    db_restore db_restore_and_reopen db_delete_and_reopen
} {
    proc ::$_bs_stub {args} [list ::bs::skip unsupported_tcl_api "$_bs_stub is not supported"]
}
unset _bs_stub

rename ::unknown ::_bs_orig_unknown
proc ::unknown {cmd args} {
    if {[string match "faultsim_*" $cmd] || [string match "sqlite3_*" $cmd]} {
        ::bs::skip unsupported_tcl_api "$cmd is not supported"
    }
    return [uplevel 1 [list ::_bs_orig_unknown $cmd {*}$args]]
}

rename ::source ::_bs_orig_source
proc ::source {args} {
    set path [lindex $args end]
    if {[file tail $path] eq "tester.tcl"} {
        reset_db
        return ""
    }
    if {![file exists $path]} {
        ::bs::skip missing_file_or_setup "missing sourced file: [file tail $path]"
    }
    return [uplevel 1 [list ::_bs_orig_source {*}$args]]
}

proc ::bs::main {argv} {
    variable bridge
    variable lib
    variable workdir
    variable mode
    variable relax_errmsg
    set test_file ""
    set i 0
    while {$i < [llength $argv]} {
        set a [lindex $argv $i]
        incr i
        switch -- $a {
            --bridge { set bridge [lindex $argv $i]; incr i }
            --lib { set lib [lindex $argv $i]; incr i }
            --workdir { set workdir [lindex $argv $i]; incr i }
            --mode { set mode [lindex $argv $i]; incr i }
            --relax-errmsg { set relax_errmsg 1 }
            -- {
                while {$i < [llength $argv]} {
                    set a [lindex $argv $i]
                    incr i
                    if {$test_file ne ""} { ::bs::die "unexpected argument: $a" }
                    set test_file $a
                }
                break
            }
            -* { ::bs::die "unknown option: $a" }
            default {
                if {$test_file ne ""} { ::bs::die "unexpected argument: $a" }
                set test_file $a
            }
        }
    }
    if {$bridge eq "" || $lib eq "" || $workdir eq "" || $test_file eq ""} {
        ::bs::die "usage: tester_compat.tcl --bridge PATH --lib PATH --workdir DIR [--mode stock|bsqlite] [--relax-errmsg] TEST.test"
    }
    set bridge [file normalize $bridge]
    set lib [file normalize $lib]
    set workdir [file normalize $workdir]
    set test_file [file normalize $test_file]
    ::bs::init_caps $mode
    cd $workdir
    set fname [file tail $test_file]
    if {[catch {::bs::start_bridge} res opts]} {
        if {!$::bs::bridge_reported} {
            set ::bs::bridge_reported 1
            incr ::bs::fail
            puts "FAIL $fname: bridge start error=[list $res]"
        }
        ::bs::stop_bridge
        puts "RESULT file=$fname pass=0 fail=$::bs::fail skip_api=0 skip_sql=0 skip_cap=0 skip_eqp=0 skip_setup=0 err_msg_diff=0 total=$::bs::fail"
        exit 1
    }
    set ::argv0 $test_file
    set ::argv {}
    set ::argc 0
    set ::testdir [file dirname $test_file]
    set ::testprefix ""
    set ::AUTOVACUUM 0
    set rc [catch {uplevel #0 [list ::_bs_orig_source $test_file]} res opts]
    set ec [::bs::errorcode $rc $opts]
    if {$::bs::bridge_failed || [lindex $ec 0] eq "BS_BRIDGE_ERR"} {
        if {!$::bs::bridge_reported} {
            set ::bs::bridge_reported 1
            incr ::bs::fail
            set bmsg [expr {$::bs::bridge_err_msg ne "" ? $::bs::bridge_err_msg : $res}]
            puts "FAIL $fname: bridge error=[list $bmsg]"
        }
    } elseif {$rc != 0 && $rc != 2} {
        if {$ec ne "BS_FINISH"} {
            if {[lindex $ec 0] eq "BS_SKIP"} {
                ::bs::record_skip [lindex $ec 1]
                puts "SKIP $fname ([lindex $ec 1]): $res"
            } else {
                set kind ""
                if {[lindex $ec 0] eq "BS_SQL_ERR"} {
                    set kind [::bs::classify_err $res]
                }
                if {$kind ne ""} {
                    ::bs::record_skip $kind
                    puts "SKIP $fname ($kind): $res"
                } else {
                    incr ::bs::fail
                    puts "FAIL $fname: uncaught error=[list $res]"
                }
            }
        }
    }
    ::bs::stop_bridge
    set total [expr {
        $::bs::pass + $::bs::fail + $::bs::skip_api + $::bs::skip_sql +
        $::bs::skip_cap + $::bs::skip_eqp + $::bs::skip_setup + $::bs::err_msg_diff
    }]
    puts "RESULT file=$fname pass=$::bs::pass fail=$::bs::fail skip_api=$::bs::skip_api skip_sql=$::bs::skip_sql skip_cap=$::bs::skip_cap skip_eqp=$::bs::skip_eqp skip_setup=$::bs::skip_setup err_msg_diff=$::bs::err_msg_diff total=$total"
    exit [expr {$::bs::fail > 0 ? 1 : 0}]
}

::bs::main $argv
