# path.pl <file.sass>...: the longest forward path of each listing (every loop once) and its instruction mix.
for my $f (@ARGV){ open F,$f; my (@o,@t,%ix); while(<F>){ chomp; my($a,$i)=split /\s\s/,$_,2; $a=hex $a; $ix{$a}=@o; push @o,$a; push @t,$i } close F; my $n=@o;
 my @best=(0)x($n+1); my @nx=($n)x($n+1);
 for my $i (reverse 0..$n-1){ my $t=$t[$i]; my @s; my $u=($t!~/^@/);
  if ($t=~/\b(?:BRA|CALL\S*)\b.*?0x([0-9a-f]+)$/){ my $d=$ix{hex $1}; push @s,$d if defined $d && $d>$i; push @s,$i+1 if !($u && $t!~/BRA !?U?P\d/) || (defined $d && $d<=$i); }
  elsif ($u && $t=~/^(EXIT|RET)/){ } else { push @s,$i+1 }
  my ($m,$k)=(0,$n); for (@s){ if ($best[$_]>=$m){ $m=$best[$_]; $k=$_ } } $best[$i]=$m+1; $nx[$i]=$k; }
 my %c; my $i=0; while($i<$n){ my $x=$t[$i]; my $c;
  if ($x=~/1\.1754943508/){$c="legacy-test"} elsif ($x=~/0x45495676/){$c="tag"} elsif ($x=~/^(@\S+ )?ISETP.*\.EX|LDG.E.64|^(@\S+ )?IMAD\.X|SEL .*0xffffffff/){$c="guard64"} elsif($x=~/FSETP.NAN|2\.14748364|4\.29496/){$c="f2i-clamp"} elsif($x=~/IMAD\.MOV|IMAD\.U32 R\d+, RZ, RZ|CS2R|UMOV|R2UR|P2R|^(@\S+ )?MOV/){$c="copy"} elsif ($x=~/^(@\S+ )?(\S+?)[. ]/){$c=$2} $c{$c}++; $i=$nx[$i] }
 printf "%s static %d longest %d\n  %s\n",$f,$n,$best[0],join " ",map{"$_:$c{$_}"} sort{$c{$b}<=>$c{$a}}keys %c; }
