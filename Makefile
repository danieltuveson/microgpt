CFLAGS = -O2 -g -Wall -Wextra
objects = microgpt.o

gpt: $(objects)
	$(CC) $(CFLAGS) $(objects) -o gpt -lm

clean:
	rm -f gpt *.o *.a *.so
	rm -rf *.dSYM

