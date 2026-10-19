include ../make.inc

RANDSVD_OBJ = gallery_randsvd.o

.PHONY: all clean

all: test_MPQR_all.exe test_fig2_condhist.exe test_ez.exe

$(RANDSVD_OBJ): gallery_randsvd.cu
	$(NVCC) $(NVCCFLAGS) -I../include -c $< -o $@

test_MPQR_all.exe: test_MPQR_all.cpp $(RANDSVD_OBJ) ../$(TARGET_LIB)
	$(NVCC) $(NVCCFLAGS) -I../include $< $(RANDSVD_OBJ) ../$(TARGET_LIB) \
		-lcusolver -lcublas -lcurand -o $@

test_fig2_condhist.exe: test_fig2_condhist.cpp $(RANDSVD_OBJ) ../$(TARGET_LIB)
	$(NVCC) $(NVCCFLAGS) -I../include $< $(RANDSVD_OBJ) ../$(TARGET_LIB) \
		-lcusolver -lcublas -lcurand -o $@

test_ez.exe: test_ez.cpp ../$(TARGET_LIB)
	$(NVCC) $(NVCCFLAGS) -I../include $< ../$(TARGET_LIB) \
		-lcusolver -lcublas -lcurand -o $@

clean:
	$(RM) -f *.exe *.o
