include ../make.inc

OBJS = utils.o sketch_matrix.o mpqr.o \
       SCQR.o mpSCQR.o mpEVDQR.o LUCQR.o mpLUCQR.o mpHQR.o \
       RCQR.o mpRCQR.o

.PHONY: clean

../$(TARGET_LIB): $(OBJS)
	$(RM) -f ../$(TARGET_LIB)
	$(AR) rcs $@ $(OBJS)

%.o: %.cu ../include/utils.hpp
	$(NVCC) $(NVCCFLAGS) -I../include -c $< -o $@

mpqr.o: ../include/mpqr.hpp

sketch_matrix.o RCQR.o mpRCQR.o: ../include/sketch_matrix.hpp

clean:
	$(RM) -f *.o *.exe ../$(TARGET_LIB)
