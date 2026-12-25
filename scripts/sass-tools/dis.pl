# dis.pl <raw> <out.sass>: the shader code of an unpacked NVIDIA binary (from 0x138 to the trailing self-branch).
# Instructions nvdisasm does not know are printed as UNK_<opcode>. NVDISASM names the disassembler.
my ($raw,$out)=@ARGV; my $N=$ENV{NVDISASM} // "nvdisasm";
open F,"<:raw",$raw; local $/; my $d=<F>; close F; my $start=0x138; my $end;
# self branch: opcode 947 with offset -16
for (my $o=$start;$o+16<=length $d;$o+=16){ my ($a,$b)=unpack "V2",substr($d,$o,8); if (($a&0xfff)==0x947 && $b==0xfffffff0){ $end=$o+16; } }
$end//=length($d)-((length($d)-$start)%16); my $code=substr($d,$start,$end-$start); my %unk; my $nop=pack("H*","187900000000000000000000"."00c00f00"); $/="\n";
for my $it (1..60){ open G,">:raw","$out.bin"; print G $code; close G; my @e=`$N --binary SM89 $out.bin 2>&1 >$out.txt`; my %a; for (@e){ $a{hex $1}=1 if /at address (0x[0-9a-f]+)/ } last unless %a; for my $o (keys %a){ $unk{$o}=unpack("H*",substr($code,$o,16)); substr($code,$o,16)=$nop } }
open T,"$out.txt"; open O,">$out"; my %h; my $n=0;
while(<T>){ next unless m#^\s*/\*([0-9a-f]+)\*/\s+(.*?)\s*;#; my ($o,$i)=(hex $1,$2); if ($unk{$o}){ my $op=unpack("v",pack "H*",substr($unk{$o},0,4))&0xfff; $i=sprintf "UNK_%03x %s",$op,$unk{$o} } printf O "%05x  %s\n",$o,$i; (my $m=$i)=~s/^\@!?U?P\w+\s+//; $m=~s/\s.*//; next if $m eq "NOP"; $h{$m}++; $n++ }
printf "%s: %d instructions, %d unknown\n",$out,$n,scalar keys %unk; my %g; $g{(split /\./,$_)[0]}+=$h{$_} for keys %h; print join(" ",map{"$_:$g{$_}"} sort{$g{$b}<=>$g{$a}}keys %g),"\n";
