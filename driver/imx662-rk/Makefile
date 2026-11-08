obj-m := imx662_rk.o
imx662_rk-y := imx662_rk_main.o v4l2-cci.o
ccflags-y += -DCONFIG_V4L2_CCI_I2C=1 -I$(src)

KVER ?= $(shell uname -r)
KDIR ?= /lib/modules/$(KVER)/build

all:
	$(MAKE) -C $(KDIR) M=$(CURDIR) modules
clean:
	$(MAKE) -C $(KDIR) M=$(CURDIR) clean
