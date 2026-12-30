CC = gcc
CFLAGS = -std=c99 -O2 -I.

test: scorer_test stream_test
	./scorer_test
	./stream_test

scorer_test: uglad.c test_main.c
	$(CC) $(CFLAGS) -Isynthetic uglad.c test_main.c -o $@

stream_test: uglad.c uglad_stream.c stream_test.c
	$(CC) $(CFLAGS) -Icwru uglad.c uglad_stream.c stream_test.c -o $@

clean:
	rm -f scorer_test stream_test scorer_test.exe stream_test.exe
