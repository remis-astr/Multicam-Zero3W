obj-m := imx327_rk.o
imx327_rk-y := imx327_rk_main.o v4l2-cci.o
# v4l2-cci (bundled, Linux 6.12): build its I2C regmap helper too
ccflags-y += -DCONFIG_V4L2_CCI_I2C=1

KVER ?= $(shell uname -r)
KDIR ?= /lib/modules/$(KVER)/build

all:
	$(MAKE) -C $(KDIR) M=$(CURDIR) modules
clean:
	$(MAKE) -C $(KDIR) M=$(CURDIR) clean
