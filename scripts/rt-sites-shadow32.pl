#!/usr/bin/env perl
# Generates crates/victory-shader/src/rt_sites/shadow32.rs from vodka's
# RTShadowTrace32 replacement headers. Args: <vodka-map.md> <replace dir>
use strict; use warnings;
my ($map, $dir) = @ARGV;
open my $m, '<', $map or die;
my @progs;
while (<$m>) {
  next unless /^\| ([0-9a-f]{16}) \| replace:compute \| ([0-9a-f]{16}) \| rtdirectionalshadows:(CS_RTShadowTrace32\S*?)_[0-9a-f]{8}_Wrapped \|/;
  push @progs, [$1, $2, $3];
}
my %mean = (Hit=>'H', Instance=>'I', CommittedTOrEntry=>'T', BaryI=>'BI', BaryJ=>'BJ', HitKind=>'K', count=>'N');
my %field = (Contribution=>1, Base=>2, Geometry=>4, Primitive=>8);
my $total = 0;
print "// Generated from vodka's shaders/replace/<theirs>.compute.hlsl headers (their site tables)\n";
print "// and <theirs>.compute.views; data only, read by `rt_sites.rs`. vodka:\n";
print "// https://github.com/skuza-oss/vodka, GPL-3.0 like this project.\n";
print "&[\n";
for my $p (sort { $a->[2] cmp $b->[2] } @progs) {
  my ($theirs, $ours, $name) = @$p;
  open my $v, '<', "$dir/$theirs.compute.views" or die "$theirs views";
  my @views; while (<$v>) { next if /^#/; my @f = split; push @views, $f[2] if @f == 3; }
  open my $h, '<', "$dir/$theirs.compute.hlsl" or die;
  my @sites;
  while (<$h>) {
    next unless /^\/\/ \| (\d+) \| (near|far) \| (0x[0-9a-f]+) \| (0x[0-9a-f]+) \| scene(\d) \| (const|_\d+ \(v(\d+)\)) \| _\d+ \(v(\d+)\) \| asfloat\((\d+)u\) \| 65535u > v(\d+) \((0x[0-9a-f]+)\) \| (.*?) \| (.*?) \|?\s*$/;
    my ($n,$form,$e,$x,$view,$flagsfull,$freg,$tmin,$tmax,$count,$stop,$outs,$fields) = ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13);
    my $flags = $flagsfull eq 'const' ? 'C' : "R($freg)";
    my @o;
    while ($outs =~ /_\d+ v(\d+) (\w+)/g) { die "meaning $2" unless $mean{$2}; push @o, "($1, $mean{$2})"; }
    my $fm = 0; for my $f (split /,\s*/, $fields) { $fm |= ($field{$f} // 0) if $f ne 'none'; }
    my $fo = $form eq 'near' ? 'Near' : 'Far';
    push @sites, sprintf("            s(%s, %s, %s, %d, %s, %d, %#x, %d, %s, &[%s], %d),", $fo, $e, $x, $view, $flags, $tmin, $tmax, $count, $stop, join(', ', @o), $fm);
  }
  die "$theirs: no sites" unless @sites;
  $total += @sites;
  printf "    Program {\n        ours: 0x%s,\n        theirs: 0x%s,\n        name: \"%s\",\n        views: &[%s],\n        sites: &[\n", $ours, $theirs, $name, join(', ', @views);
  print "$_\n" for @sites;
  print "        ],\n    },\n";
}
print "]\n";
print STDERR "programs ", scalar(@progs), " sites $total\n";
