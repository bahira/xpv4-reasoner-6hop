CC      ?= gcc
CFLAGS  ?= -O3 -march=native -ffp-contract=off -fopenmp
LDLIBS  ?= -lm

xp_reasoner: xp_reasoner_6hop.c
	$(CC) $(CFLAGS) $< -o $@ $(LDLIBS)

.PHONY: smoke run clean

smoke: xp_reasoner
	./xp_reasoner smoke

run: xp_reasoner
	./xp_reasoner

clean:
	rm -f xp_reasoner xp_reasoner.exe
